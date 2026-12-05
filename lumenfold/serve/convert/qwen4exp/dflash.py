"""Auxiliary DFlash / DFlash 2 drafter planning and recipe binding for qwen4exp."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch

from lumenfold.serve.convert.common import dflash as common_dflash
from lumenfold.serve.convert.common.conversion import encode_tensor_payload
from lumenfold.serve.convert.common.inventory import BF16, TensorSpec, W8
from lumenfold.serve.convert.common.recipe import (
    Concat,
    TensorRecipe,
    materialize_recipe,
    preflight_source_reader,
    source,
)
from lumenfold.serve.convert.common.safetensors import ShardReader
from . import inventory as inv


@dataclass(frozen=True)
class DFlashPlan:
    geometry: common_dflash.Geometry
    specs: tuple[TensorSpec, ...]
    recipes: dict[str, TensorRecipe]

    @property
    def geometry_block(self) -> dict:
        return common_dflash.geometry_block(self.geometry)

    @property
    def target_layers(self) -> tuple[int, ...]:
        return self.geometry.target_feature_layers


def _spec(name: str, shape: tuple[int, ...], fmt: str) -> TensorSpec:
    return inv.tensor_spec(name, shape, fmt)


def build_specs_and_recipes(
    d: common_dflash.Geometry,
    target,
) -> tuple[tuple[TensorSpec, ...], dict[str, TensorRecipe]]:
    """Build all persistent DFlash / DFlash2 specs and recipes matching family::bind_dflash."""
    hidden = target.hidden
    specs: list[TensorSpec] = [
        _spec("dflash/feature_projection", (hidden, d.feature_rows), W8),
        _spec("dflash/context_norm", (hidden,), BF16),
    ]
    recipes: dict[str, TensorRecipe] = {
        "dflash/feature_projection": TensorRecipe(
            "dflash/feature_projection", source("fc.weight", (hidden, d.feature_rows))
        ),
        "dflash/context_norm": TensorRecipe(
            "dflash/context_norm", source("hidden_norm.weight", (hidden,))
        ),
    }

    for layer in range(d.layers):
        p = f"dflash/layers/{layer}/"
        s = f"layers.{layer}."
        layer_specs = [
            _spec(p + "input_norm", (hidden,), BF16),
            _spec(p + "attention/query_key_value", (d.query_size + 2 * d.kv_size, hidden), W8),
            _spec(p + "attention/query_norm", (d.head_dim,), BF16),
            _spec(p + "attention/key_norm", (d.head_dim,), BF16),
            _spec(p + "attention/output", (hidden, d.query_size), W8),
            _spec(p + "post_attention_norm", (hidden,), BF16),
            _spec(p + "mlp/gate_up", (2 * d.intermediate, hidden), W8),
            _spec(p + "mlp/down", (hidden, d.intermediate), W8),
        ]
        layer_recipes = [
            TensorRecipe(p + "input_norm", source(s + "input_layernorm.weight", (hidden,))),
            TensorRecipe(
                p + "attention/query_key_value",
                Concat(
                    (
                        source(s + "self_attn.q_proj.weight", (d.query_size, hidden)),
                        source(s + "self_attn.k_proj.weight", (d.kv_size, hidden)),
                        source(s + "self_attn.v_proj.weight", (d.kv_size, hidden)),
                    ),
                    0,
                ),
            ),
            TensorRecipe(p + "attention/query_norm", source(s + "self_attn.q_norm.weight", (d.head_dim,))),
            TensorRecipe(p + "attention/key_norm", source(s + "self_attn.k_norm.weight", (d.head_dim,))),
            TensorRecipe(p + "attention/output", source(s + "self_attn.o_proj.weight", (hidden, d.query_size))),
            TensorRecipe(p + "post_attention_norm", source(s + "post_attention_layernorm.weight", (hidden,))),
            TensorRecipe(
                p + "mlp/gate_up",
                Concat(
                    (
                        source(s + "mlp.gate_proj.weight", (d.intermediate, hidden)),
                        source(s + "mlp.up_proj.weight", (d.intermediate, hidden)),
                    ),
                    0,
                ),
            ),
            TensorRecipe(p + "mlp/down", source(s + "mlp.down_proj.weight", (hidden, d.intermediate))),
        ]
        if d.conv_kernel:
            for conv in ("attention_conv", "mlp_conv"):
                layer_specs.extend(
                    (
                        _spec(p + conv + "/base_kernel", (2, d.conv_kernel, hidden), BF16),
                        _spec(p + conv + "/kernel_projection", (d.conv_rows, hidden), W8),
                    )
                )
                layer_recipes.extend(
                    (
                        TensorRecipe(
                            p + conv + "/base_kernel",
                            source(s + conv + ".base_kernel", (2, d.conv_kernel, hidden)),
                        ),
                        TensorRecipe(
                            p + conv + "/kernel_projection",
                            source(s + conv + ".kernel_projection.weight", (d.conv_rows, hidden)),
                        ),
                    )
                )
        specs.extend(layer_specs)
        for recipe in layer_recipes:
            recipes[recipe.object_name] = recipe

    specs.append(_spec("dflash/final_norm", (hidden,), BF16))
    recipes["dflash/final_norm"] = TensorRecipe("dflash/final_norm", source("norm.weight", (hidden,)))

    if d.selector_rank:
        specs.extend(
            (
                _spec("dflash/selector/hidden_projection", (d.selector_rank, hidden), W8),
                _spec("dflash/selector/predecessor_codebook", (target.vocab, d.selector_rank), BF16),
                _spec("dflash/selector/successor_codebook", (target.vocab, d.selector_rank), BF16),
            )
        )
        recipes["dflash/selector/hidden_projection"] = TensorRecipe(
            "dflash/selector/hidden_projection",
            source("candidate_selector.hidden_projection.weight", (d.selector_rank, hidden)),
        )
        recipes["dflash/selector/predecessor_codebook"] = TensorRecipe(
            "dflash/selector/predecessor_codebook",
            source("candidate_selector.predecessor_codebook", (target.vocab, d.selector_rank)),
        )
        recipes["dflash/selector/successor_codebook"] = TensorRecipe(
            "dflash/selector/successor_codebook",
            source("candidate_selector.successor_codebook", (target.vocab, d.selector_rank)),
        )

    return tuple(specs), recipes


def prepare(dflash_model_dir: str | Path, target) -> DFlashPlan:
    model_dir = Path(dflash_model_dir)
    config: Mapping = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    geometry = common_dflash.geometry_from_config(config, target)
    specs, recipes = build_specs_and_recipes(geometry, target)
    return DFlashPlan(geometry=geometry, specs=specs, recipes=recipes)


def encode_object(plan: DFlashPlan, reader: ShardReader, spec: TensorSpec, device: torch.device) -> bytes:
    tensor = materialize_recipe(plan.recipes[spec.name], reader)
    if spec.format == BF16 and tensor.dtype == torch.float32:
        tensor = tensor.to(torch.bfloat16)
    return encode_tensor_payload(tensor, spec, device)


def preflight(reader: ShardReader, plan: DFlashPlan) -> None:
    preflight_source_reader(reader, tuple(plan.recipes.values()))
