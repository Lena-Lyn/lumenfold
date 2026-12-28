"""Convert the NVFP4 safetensors release of a hyper-connected hybrid checkpoint.

The release is a ModelOpt `MIXED_PRECISION` export: the routed experts are NVFP4 with a
second-level scale per expert and projection, the n-gram table is FP8 with one scale, and
everything else is BF16. The artifact keeps the experts' words and calibration as they are, for
the TRT-LLM runner on the device; the dense projections become W8, as the GGUF path has them,
and so do the hyper-connection mixers' low-rank projections, which the GGUF path keeps BF16 (at
BF16 they were a fifth of the bytes a decoded token reads). The n-gram table stays FP8 E4M3
with that one scale, resident in host memory: the kernel multiplies the stored codes by the
scale when it gathers a row. GGUF artifacts that already store the table as IQ4_NL still load.

The HF and engine conventions differ in one place: HF stores every hyper-connection, indexer and
n-gram RMS-norm weight zero-centred (the module computes `(1 + w) * x`), and the engine reads the
folded `1 + w`, as the GGUF carries them. The attention q/k norms are the exception the engine
shares with HF, and the GDN norm is not zero-centred in either.

The NextN draft head is converted unless `--no-mtp` asks otherwise. Its experts are FP8 with a
scale per 128 x 128 block in the release; they are dequantised and stored W8, as the GGUF path
stores them, so `--spec mtp` runs them through the same device MoE as any W8 layer. Beside it goes
a shortlist head for `--lm-head-draft`, unless `--no-draft-head`: the output head's rows for the
131,072 tokens the bundled frequency ranking counts most, at Q4, so a draft step reads about a
quarter of the full head's 675 MB. The vision tower stays in the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import time
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import torch

from lumenfold.serve.artifact.container import ArtifactIdentity, ArtifactWriter
from lumenfold.serve.artifact.layouts import encode_direct, encode_nvfp4, row_scale_f32_geometry, row_scale_geometry
from lumenfold.serve.convert.common import conversion as family_conversion
from lumenfold.serve.convert.common.checkpoint import tokenizer_domain
from lumenfold.serve.convert.common.inventory import Q4, TensorSpec
from lumenfold.serve.convert.common.qwen4exp import geometry_block
from lumenfold.serve.convert.common.recipe import (
    Concat, Reshape, Slice, TensorRecipe, Transpose, attention_qproj_part, materialize_recipe,
    preflight_source_reader, source,
)
from lumenfold.serve.convert.common.safetensors import ShardReader

from . import dflash as q4_dflash
from . import draft_head as shortlist
from . import inventory as inv

RECIPE_ID = "qwen4exp-modelopt-nvfp4-v1"
WEIGHTS_ID = "routed-nvfp4-hc-v1"

NVFP4 = "NVFP4"
BLOCK_SCALE_LAYOUT = "blockscale-k16-m128x4-v1"
GATE_UP_SUFFIX = "/mlp/routed_gate_up"
DOWN_SUFFIX = "/mlp/routed_down"
SCALE_SUFFIXES = ("_scale", "_act_scale", "_alpha")
_NVFP4_BLOCK = 16

_DIRECT = {inv.BF16: torch.bfloat16, inv.FP32: torch.float32, inv.I32: torch.int32}
_EXPERTS = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts")
MTP_BLOCK = "mtp.layers.0."
MTP_EXPERTS = MTP_BLOCK + "mlp.experts"
MTP_ROUTED = ("mtp/layer/mlp/routed_gate_up", "mtp/layer/mlp/routed_down")
_FP8_BLOCK = 128
_NGRAM_TABLE = re.compile(r"model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding")


# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------


def text_config(config: Mapping, *, mtp: bool = False) -> dict:
    """The text tower's config as the geometry resolver reads it; the NextN head only if asked."""
    text = dict(config.get("text_config", config))
    text.update(architectures=["Qwen4ExpForCausalLM"], model_type="qwen4_exp",
                image_token_id=config.get("image_token_id", text.get("image_token_id")),
                mtp_num_hidden_layers=int(text.get("mtp_num_hidden_layers") or 0) if mtp else 0)
    return text


def validate_mtp(text: Mapping) -> None:
    """Refuse a NextN head the engine's draft path would run differently than the release.

    The engine carries one draft block, a full-attention trunk block fed by the shared token
    embedding and the trunk's last wide residual, at the trunk's RoPE.
    """
    if int(text.get("mtp_num_hidden_layers") or 0) != 1:
        raise ValueError("the engine's draft head is one block; mtp_num_hidden_layers must be 1")
    if text.get("mtp_use_dedicated_embeddings"):
        raise ValueError("a NextN head with its own embedding table is not supported")
    head = text.get("mtp") or {}
    if list(head.get("layer_types", ["full_attention"])) != ["full_attention"]:
        raise ValueError(f"the NextN block must be full attention, not {head.get('layer_types')}")
    if head.get("mtp_use_hidden_state_from_layer") is not None:
        raise ValueError("the NextN head must read the trunk's last hidden state")
    trunk = (text.get("rope_parameters") or {}).get("rope_theta", text.get("rope_theta"))
    if "rope_theta" in head and trunk is not None and float(head["rope_theta"]) != float(trunk):
        raise ValueError("the NextN block's RoPE differs from the trunk's, which the engine reuses")


def mtp_expert_quantization(config: Mapping) -> str | None:
    """`FP8_PB_WO` for 128 x 128 block-scaled FP8 draft experts, None for BF16 ones."""
    quantized = (config.get("quantization_config") or {}).get("quantized_layers") or {}
    entry = quantized.get(MTP_EXPERTS)
    if entry is None:
        return None
    if entry.get("quant_algo") == "FP8_PB_WO" and entry.get("group_size") == _FP8_BLOCK:
        return "FP8_PB_WO"
    raise ValueError(f"{MTP_EXPERTS}: quant_algo {entry.get('quant_algo')!r} is not one this "
                     "converter reads")


_COMPRESSED_TENSORS_ACT_SCALE = 32.0
_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGML_TYPE_F32 = 0


def validate_quantization(config: Mapping, layers: int) -> tuple[int, str]:
    """Validate ModelOpt or compressed-tensors NVFP4 layout; return (ple_layer, quant_format)."""
    quant = config.get("quantization_config")
    if not isinstance(quant, Mapping):
        raise ValueError("missing quantization_config")
    method = quant.get("quant_method")
    if method == "modelopt":
        quantized = quant.get("quantized_layers")
        if not isinstance(quantized, Mapping):
            raise ValueError("ModelOpt quantization_config has no quantized_layers")
        experts: set[int] = set()
        tables: set[int] = set()
        for name, entry in quantized.items():
            algo = entry.get("quant_algo") if isinstance(entry, Mapping) else None
            if name.startswith("mtp."):
                continue  # the NextN head's experts: `mtp_expert_quantization`
            if (match := _EXPERTS.fullmatch(name)) and algo == "NVFP4" and entry.get("group_size") == 16:
                experts.add(int(match[1]))
            elif (match := _NGRAM_TABLE.fullmatch(name)) and algo == "FP8":
                tables.add(int(match[1]))
            else:
                raise ValueError(f"{name}: quant_algo {algo!r} is not one this converter reads")
        if experts != set(range(layers)):
            raise ValueError("every text layer's routed experts must be NVFP4 with 16-value groups")
        if len(tables) > 1:
            raise ValueError("expected at most one FP8 n-gram table")
        return next(iter(tables), -1), "modelopt"
    if method == "compressed-tensors":
        groups = quant.get("config_groups")
        group0 = groups.get("group_0") if isinstance(groups, Mapping) else None
        if not isinstance(group0, Mapping) or group0.get("format") != "nvfp4-pack-quantized":
            raise ValueError("compressed-tensors requires config_groups.group_0 format 'nvfp4-pack-quantized'")
        targets = group0.get("targets") or []
        if "FusedMoE" not in targets:
            raise ValueError(f"compressed-tensors group_0 targets must include 'FusedMoE', got {targets!r}")
        weights = group0.get("weights") or {}
        if (weights.get("num_bits") != 4 or weights.get("group_size") != _NVFP4_BLOCK or
                weights.get("scale_dtype") != "torch.float8_e4m3fn"):
            raise ValueError(f"compressed-tensors NVFP4 weights mismatch: {weights!r}")
        text = config.get("text_config", config)
        ple_ids = text.get("ple_layer_ids") or []
        if len(ple_ids) > 1:
            raise ValueError(f"expected at most one PLE layer, got {ple_ids!r}")
        table_layer = -1
        if ple_ids:
            if text.get("ple_embedding_dtype") != "float8_e4m3fn":
                raise ValueError(
                    f"compressed-tensors PLE requires float8_e4m3fn, got {text.get('ple_embedding_dtype')!r}")
            table_layer = int(ple_ids[0]) - 1
        return table_layer, "compressed_tensors"
    raise ValueError(f"unsupported quant_method {method!r}; expected 'modelopt' or 'compressed-tensors'")


# --------------------------------------------------------------------------------------------
# Inventory: the GGUF path's objects, with the routed experts in NVFP4
# --------------------------------------------------------------------------------------------


def _nvfp4_specs(name: str, shape: tuple[int, int], second_level: int, experts: int) -> list[TensorSpec]:
    return [
        TensorSpec(name, shape, NVFP4, BLOCK_SCALE_LAYOUT),
        TensorSpec(name + "_scale", (second_level,), inv.FP32, inv.CONTIGUOUS_LAYOUT),
        TensorSpec(name + "_act_scale", (experts,), inv.FP32, inv.CONTIGUOUS_LAYOUT),
        TensorSpec(name + "_alpha", (experts,), inv.FP32, inv.CONTIGUOUS_LAYOUT),
    ]


def routed_nvfp4_specs(specs: Sequence, g: inv.Geometry) -> tuple:
    out: list = []
    for spec in specs:
        if isinstance(spec, TensorSpec) and spec.name.startswith("text/layers/"):
            if spec.name.endswith(GATE_UP_SUFFIX):
                out.extend(_nvfp4_specs(spec.name, spec.shape, 2 * g.experts, g.experts))
                continue
            if spec.name.endswith(DOWN_SUFFIX):
                out.extend(_nvfp4_specs(spec.name, spec.shape, g.experts, g.experts))
                continue
        out.append(spec)
    return tuple(out)


_MIXER_PROJECTION = re.compile(r".*(?:hc_attn|hc_ffn|output_hc|head_hc)/(?:down|up)")


def w8_mixer_specs(specs: Sequence) -> tuple:
    """Every hyper-connection mixer's low-rank `down` and `up` stored W8 instead of BF16."""
    return tuple(inv.tensor_spec(spec.name, spec.shape, inv.W8)
                 if isinstance(spec, TensorSpec) and _MIXER_PROJECTION.fullmatch(spec.name) else spec
                 for spec in specs)


def draft_head_specs(g: inv.Geometry) -> tuple[TensorSpec, ...]:
    return (TensorSpec(shortlist.DRAFT_HEAD_OBJECT, (g.draft_vocab, g.hidden), Q4, inv.ROW_SPLIT_LAYOUT),
            inv.tensor_spec(shortlist.DRAFT_HEAD_TOKEN_IDS_OBJECT, (g.draft_vocab,), inv.I32))


def is_routed_object(name: str) -> bool:
    if not name.startswith("text/layers/"):
        return False
    return any(name.endswith(suffix + extra) for suffix in (GATE_UP_SUFFIX, DOWN_SUFFIX)
               for extra in ("",) + SCALE_SUFFIXES)


# --------------------------------------------------------------------------------------------
# Recipes over the HF names (the reader folds `model.language_model.` to `model.`)
# --------------------------------------------------------------------------------------------


def _hyper_connection(g, src: str, dst: str, with_inject: bool) -> list[TensorRecipe]:
    recipes = [
        TensorRecipe(dst + "norm", source(src + "hc_norm.weight", (g.residual,))),
        TensorRecipe(dst + "down", source(src + "input_mix_weight_down.weight", (g.hc_low_rank, g.residual))),
        TensorRecipe(dst + "up", source(src + "input_mix_weight_up.weight", (g.residual, g.hc_low_rank))),
    ]
    if with_inject:
        recipes.append(TensorRecipe(dst + "inject",
                                    source(src + "block_inject_weight.weight", (g.hc_streams, g.residual))))
    return recipes


def _taps(name: str, channels: int, kernel: int):
    """A depthwise Conv1d weight [channels, 1, kernel] as the engine's [kernel, channels]."""
    return Transpose(Reshape(source(name, (channels, 1, kernel)), (channels, kernel)), (1, 0))


def _ple(g, blk: str, dst: str) -> list[TensorRecipe]:
    src = blk + "ple."
    return [
        TensorRecipe(dst + "key", source(src + "key_proj.weight", (g.residual, g.ple_embed))),
        TensorRecipe(dst + "value", source(src + "value_proj.weight", (g.hidden, g.ple_embed))),
        TensorRecipe(dst + "norm_key", source(src + "norm_key.weight", (g.residual,))),
        TensorRecipe(dst + "norm_query", source(src + "norm_query.weight", (g.residual,))),
        TensorRecipe(dst + "norm_conv", source(src + "norm_conv.weight", (g.residual,))),
        TensorRecipe(dst + "convolution", _taps(src + "conv1d.weight", g.residual, g.ple_conv_kernel)),
    ]


def _attention(g, blk: str, dst: str) -> list[TensorRecipe]:
    src = blk + "self_attn."
    q_proj = src + "q_proj.weight"
    indexer = source(src + "indexer.index_qk_proj.weight",
                     ((g.indexer_heads + 1) * g.indexer_head_dim, g.hidden))
    query_rows = g.indexer_heads * g.indexer_head_dim
    part = dict(num_heads=g.query_heads, hidden_size=g.hidden, head_dim=g.head_dim)
    return [
        TensorRecipe(dst + "query_key_gate_value", Concat((
            attention_qproj_part(q_proj, False, **part),
            source(src + "k_proj.weight", (g.kv_size, g.hidden)),
            attention_qproj_part(q_proj, True, **part),
            source(src + "v_proj.weight", (g.kv_size, g.hidden)),
        ), 0)),
        TensorRecipe(dst + "query_norm", source(src + "q_norm.weight", (g.head_dim,))),
        TensorRecipe(dst + "key_norm", source(src + "k_norm.weight", (g.head_dim,))),
        TensorRecipe(dst + "output", source(src + "o_proj.weight", (g.hidden, g.query_size))),
        TensorRecipe(dst + "indexer/query", Slice(indexer, 0, 0, query_rows)),
        TensorRecipe(dst + "indexer/key", Slice(indexer, 0, query_rows, query_rows + g.indexer_head_dim)),
        TensorRecipe(dst + "indexer/query_norm", source(src + "indexer.q_layernorm.weight", (g.indexer_head_dim,))),
        TensorRecipe(dst + "indexer/key_norm", source(src + "indexer.k_layernorm.weight", (g.indexer_head_dim,))),
    ]


def _gdn(g, blk: str, dst: str) -> list[TensorRecipe]:
    src = blk + "linear_attn."
    return [
        TensorRecipe(dst + "a_log", source(src + "A_log", (g.gdn_value_heads,))),
        TensorRecipe(dst + "dt_bias", source(src + "dt_bias", (g.gdn_value_heads,))),
        TensorRecipe(dst + "convolution", _taps(src + "conv1d.weight", g.convolution_dim, g.gdn_conv_kernel)),
        TensorRecipe(dst + "a_b_projection", Concat((
            source(src + "in_proj_a.weight", (g.gdn_value_heads, g.hidden)),
            source(src + "in_proj_b.weight", (g.gdn_value_heads, g.hidden)),
        ), 0)),
        TensorRecipe(dst + "query_key_value_z", Concat((
            source(src + "in_proj_qkv.weight", (g.convolution_dim, g.hidden)),
            source(src + "in_proj_z.weight", (g.value_dim, g.hidden)),
        ), 0)),
        TensorRecipe(dst + "norm", source(src + "norm.weight", (g.gdn_value_head_dim,))),
        TensorRecipe(dst + "output", source(src + "out_proj.weight", (g.hidden, g.value_dim))),
    ]


def _mlp(g, blk: str, dst: str) -> list[TensorRecipe]:
    src = blk + "mlp."
    shared = src + "shared_expert."
    return [
        TensorRecipe(dst + "router_shared_gate", Concat((
            source(src + "gate.weight", (g.experts, g.hidden)),
            source(src + "shared_expert_gate.weight", (1, g.hidden)),
        ), 0)),
        TensorRecipe(dst + "shared_gate_up", Concat((
            source(shared + "gate_proj.weight", (g.shared_intermediate, g.hidden)),
            source(shared + "up_proj.weight", (g.shared_intermediate, g.hidden)),
        ), 0)),
        TensorRecipe(dst + "shared_down", source(shared + "down_proj.weight", (g.hidden, g.shared_intermediate))),
    ]



def _vision_recipes(g: inv.Geometry) -> list[TensorRecipe]:
    """Safetensors vision tower. The GGUF projector path is a different entry point."""
    from lumenfold.serve.convert.common.qwen3_5 import vision_tower

    tower = vision_tower(g)
    if not tower:
        return []
    vision = g.declared.hf_config["vision_config"]
    hidden = tower["hidden"]
    channels = vision["in_channels"]
    temporal = vision["temporal_patch_size"]
    patch = vision["patch_size"]
    qkv = tower["qkv_rows"]
    intermediate = tower["intermediate"]
    merger = tower["merger_hidden"]
    src_patch = f"model.visual.patch_embed.proj."
    recipes = [
        TensorRecipe(
            "vision/patch_embedding",
            Reshape(
                source(src_patch + "weight", (hidden, channels, temporal, patch, patch)),
                (hidden, tower["patch_rows"]),
            ),
        ),
        TensorRecipe("vision/patch_embedding_bias", source(src_patch + "bias", (hidden,))),
        TensorRecipe(
            "vision/position_embedding",
            source("model.visual.pos_embed.weight", (tower["position_embeddings"], hidden)),
        ),
    ]
    for layer in range(tower["layers"]):
        src = f"model.visual.blocks.{layer}."
        dst = f"vision/layers/{layer}/"
        recipes.extend((
            TensorRecipe(dst + "attention/qkv", source(src + "attn.qkv.weight", (qkv, hidden))),
            TensorRecipe(dst + "attention/qkv_bias", source(src + "attn.qkv.bias", (qkv,))),
            TensorRecipe(dst + "attention/output", source(src + "attn.proj.weight", (hidden, hidden))),
            TensorRecipe(dst + "attention/output_bias", source(src + "attn.proj.bias", (hidden,))),
            TensorRecipe(dst + "mlp/fc1", source(src + "mlp.linear_fc1.weight", (intermediate, hidden))),
            TensorRecipe(dst + "mlp/fc1_bias", source(src + "mlp.linear_fc1.bias", (intermediate,))),
            TensorRecipe(dst + "mlp/fc2", source(src + "mlp.linear_fc2.weight", (hidden, intermediate))),
            TensorRecipe(dst + "mlp/fc2_bias", source(src + "mlp.linear_fc2.bias", (hidden,))),
            TensorRecipe(dst + "norm1/weight", source(src + "norm1.weight", (hidden,))),
            TensorRecipe(dst + "norm1/bias", source(src + "norm1.bias", (hidden,))),
            TensorRecipe(dst + "norm2/weight", source(src + "norm2.weight", (hidden,))),
            TensorRecipe(dst + "norm2/bias", source(src + "norm2.bias", (hidden,))),
        ))
    recipes.extend((
        TensorRecipe("vision/merger/fc1", source("model.visual.merger.linear_fc1.weight", (merger, merger))),
        TensorRecipe("vision/merger/fc1_bias", source("model.visual.merger.linear_fc1.bias", (merger,))),
        TensorRecipe("vision/merger/fc2", source("model.visual.merger.linear_fc2.weight", (g.hidden, merger))),
        TensorRecipe("vision/merger/fc2_bias", source("model.visual.merger.linear_fc2.bias", (g.hidden,))),
        TensorRecipe("vision/merger/norm/weight", source("model.visual.merger.norm.weight", (hidden,))),
        TensorRecipe("vision/merger/norm/bias", source("model.visual.merger.norm.bias", (hidden,))),
    ))
    return recipes


def build_recipes(g: inv.Geometry) -> tuple[TensorRecipe, ...]:
    """Every dense text object; the routed experts and the PLE table are built separately."""
    recipes = [TensorRecipe("text/token_embedding", source("model.embed_tokens.weight", (g.vocab, g.hidden)))]
    for layer in range(g.layers):
        blk = f"model.layers.{layer}."
        dst = f"text/layers/{layer}/"
        if g.ple_ngram and layer == g.ple_layer:
            recipes += _ple(g, blk, dst + "ple/")
        recipes += _hyper_connection(g, blk + "attn_hyper_connection.", dst + "hc_attn/", True)
        if layer in g.full_attention_layers:
            recipes += _attention(g, blk, dst + "attention/")
        else:
            recipes += _gdn(g, blk, dst + "gdn/")
        recipes += _hyper_connection(g, blk + "mlp_hyper_connection.", dst + "hc_ffn/", True)
        recipes += _mlp(g, blk, dst + "mlp/")
    recipes += _hyper_connection(g, "model.hyper_connection_mixer.", "text/output_hc/", False)
    head = "model.embed_tokens.weight" if g.tied_embeddings else "lm_head.weight"
    recipes.append(TensorRecipe("text/output_head", source(head, (g.vocab, g.hidden))))
    recipes.extend(_vision_recipes(g))
    return tuple(recipes)


def build_mtp_recipes(g: inv.Geometry) -> tuple[TensorRecipe, ...]:
    """The NextN head's dense objects; its routed experts are built separately.

    The engine runs one matmul over `[e; h_s]` per residual stream, so the release's two input
    projections are its column halves, the embedding's first.
    """
    layer = "mtp/layer/"
    recipes = [
        TensorRecipe("mtp/embedding_norm", source("mtp.pre_fc_norm_embedding.weight", (g.hidden,))),
        TensorRecipe("mtp/hidden_norm", source("mtp.pre_fc_norm_hidden.weight", (g.residual,))),
        TensorRecipe("mtp/input_projection", Concat((
            source("mtp.fc_embedding.weight", (g.hidden, g.hidden)),
            source("mtp.fc_hidden.weight", (g.hidden, g.hidden)),
        ), 1)),
    ]
    recipes += _hyper_connection(g, MTP_BLOCK + "attn_hyper_connection.", layer + "hc_attn/", True)
    recipes += _attention(g, MTP_BLOCK, layer + "attention/")
    recipes += _hyper_connection(g, MTP_BLOCK + "mlp_hyper_connection.", layer + "hc_ffn/", True)
    recipes += _mlp(g, MTP_BLOCK, layer + "mlp/")
    recipes += _hyper_connection(g, "mtp.hyper_connection_mixer.", "mtp/head_hc/", False)
    return tuple(recipes)


def unit_offset_objects(g: inv.Geometry) -> frozenset[str]:
    """The norms HF stores zero-centred and the engine reads folded (`1 + w`)."""
    names = {"text/output_hc/norm"}
    if g.mtp_layers:
        names.update(("mtp/embedding_norm", "mtp/hidden_norm", "mtp/head_hc/norm",
                      "mtp/layer/hc_attn/norm", "mtp/layer/hc_ffn/norm",
                      "mtp/layer/attention/indexer/query_norm", "mtp/layer/attention/indexer/key_norm"))
    for layer in range(g.layers):
        dst = f"text/layers/{layer}/"
        names.update((dst + "hc_attn/norm", dst + "hc_ffn/norm"))
        if layer in g.full_attention_layers:
            names.update((dst + "attention/indexer/query_norm", dst + "attention/indexer/key_norm"))
        if g.ple_ngram and layer == g.ple_layer:
            names.update(dst + f"ple/{leaf}" for leaf in ("norm_key", "norm_query", "norm_conv"))
    return frozenset(names)


# --------------------------------------------------------------------------------------------
# The n-gram table and its hash constants
# --------------------------------------------------------------------------------------------


class NgramTable:
    """The FP8 n-gram table kept as E4M3 codes plus its one scale.

    The export splits the table into `split_ngram_parts` row ranges, `shard_0` first; the file
    happens to store them in lexicographic order, which is why they are addressed by name.
    Codes are copied as stored. The scale is written once per row, the same scalar on every
    row, because that is the row-scale layout the artifact already describes. A head width
    divisible by 128 stores the scalar as FP32; a narrower head stores it as BF16. The bytes
    are not passed through IQ4_NL.
    """

    def __init__(self, reader: ShardReader, layer: int, parts: int, head_dim: int) -> None:
        self.reader = reader
        self.prefix = f"model.layers.{layer}.ple.ple_embedding."
        self.parts = [self.prefix + f"ngram_embedding.shard_{i}.weight" for i in range(parts)]
        if reader.has(self.prefix + f"ngram_embedding.shard_{parts}.weight"):
            raise ValueError("the checkpoint holds more n-gram shards than split_ngram_parts says")
        metadata = reader.metadata(self.parts + [self.prefix + "ngram_embedding.weight_scale"])
        self.rows = 0
        for name in self.parts:
            shape, dtype = metadata[name].shape, metadata[name].dtype
            if len(shape) != 2 or shape[1] != head_dim or dtype != "F8_E4M3":
                raise ValueError(f"{name}: expected F8_E4M3 rows of {head_dim}, not {dtype} {shape}")
            self.rows += shape[0]
        scale = reader.get(self.prefix + "ngram_embedding.weight_scale").to(torch.float32).reshape(-1)
        if scale.numel() != 1 or not (float(scale[0]) > 0 and math.isfinite(float(scale[0]))):
            raise ValueError("the n-gram table must carry one finite positive scale")
        self.scale = float(scale[0])
        self.head_dim = head_dim

    def hash_words(self, ngram: int, heads: int) -> dict[str, bytes]:
        multipliers = self.reader.get(self.prefix + "layer_multipliers").to(torch.int64).tolist()
        offsets = self.reader.get(self.prefix + "ngram_heads_offsets").to(torch.int64).tolist()
        counts = self.reader.get(self.prefix + "ngram_heads_vocab_sizes").to(torch.int64).tolist()
        if len(multipliers) != ngram or len(offsets) != heads or len(counts) != heads:
            raise ValueError("PLE hash arrays disagree with the configured n-gram and head counts")
        for i, (offset, count) in enumerate(zip(offsets, counts)):
            if (offset < 0 or count <= 0 or offset + count > self.rows or
                    (i and offset < offsets[i - 1] + counts[i - 1])):
                raise ValueError("PLE head ranges overlap or exceed the stored table")
        words: list[int] = []
        for m in multipliers:
            m &= (1 << 64) - 1
            words.extend((m & 0xFFFFFFFF, m >> 32))
        signed = [w - (1 << 32) if w >= (1 << 31) else w for w in words]
        return {
            "text/ple/multipliers": encode_direct(torch.tensor(signed, dtype=torch.int32), inv.I32),
            "text/ple/head_offsets": encode_direct(torch.tensor(offsets, dtype=torch.int32), inv.I32),
            "text/ple/head_vocab_sizes": encode_direct(torch.tensor(counts, dtype=torch.int32), inv.I32),
        }

    def _storage(self):
        shape = (self.rows, self.head_dim)
        numeric_format, _layout = inv.ple_fp8_format(self.head_dim)
        if numeric_format == inv.PLE_FP8_ROW_F32:
            return row_scale_f32_geometry(numeric_format, shape), 4
        return row_scale_geometry(numeric_format, shape), 2

    def _scale_word(self, word_bytes: int) -> bytes:
        if word_bytes == 4:
            return struct.pack("<f", self.scale)
        bits = torch.tensor([self.scale], dtype=torch.float32).to(torch.bfloat16).view(torch.uint16)
        return struct.pack("<H", int(bits.item()))

    def payload(self, device: torch.device, rows_per_chunk: int = 1 << 18) -> Iterator[bytes]:
        del device  # the table stays FP8 on the host; it is not requantised on a device
        geometry, word_bytes = self._storage()
        started = time.perf_counter()
        written = 0
        for index, name in enumerate(self.parts):
            part = self.reader.get(name)
            if part.dtype != torch.float8_e4m3fn or part.shape[1] != self.head_dim:
                raise TypeError(f"{name} is {part.dtype} {tuple(part.shape)}, expected float8_e4m3fn "
                                f"rows of {self.head_dim}")
            raw = part.detach().contiguous().view(torch.uint8)
            flat = raw.reshape(-1)
            for begin in range(0, flat.numel(), rows_per_chunk * self.head_dim):
                chunk = flat[begin:begin + rows_per_chunk * self.head_dim]
                if bool(((chunk & 0x7F) == 0x7F).any()):
                    raise ValueError(f"{name}: the n-gram table holds a non-finite FP8 code")
                blob = chunk.numpy().tobytes()
                written += len(blob)
                yield blob
            del part, raw, flat
            if (index + 1) % 16 == 0 or index + 1 == len(self.parts):
                print(f"n-gram table: {index + 1}/{len(self.parts)} shards as FP8 "
                      f"({time.perf_counter() - started:.0f} s)", flush=True)
        if written != geometry.code_plane_bytes:
            raise ValueError(f"n-gram table wrote {written} code bytes, expected {geometry.code_plane_bytes}")
        pad = geometry.scale_plane_offset - geometry.code_plane_bytes
        if pad:
            yield b"\x00" * pad
        word = self._scale_word(word_bytes)
        if len(word) != word_bytes or geometry.scale_plane_bytes != self.rows * word_bytes:
            raise ValueError("n-gram table scale plane does not hold one word per row")
        # One scalar, repeated so a row-scale reader and the kernel agree.
        per = max((1 << 20) // word_bytes, 1)
        block = word * per
        remaining = self.rows
        while remaining:
            count = min(per, remaining)
            yield block if count == per else word * count
            remaining -= count


# --------------------------------------------------------------------------------------------
# Routed experts
# --------------------------------------------------------------------------------------------


def _positive(tensor: torch.Tensor, what: str) -> float:
    value = float(tensor.reshape(()).to(torch.float32))
    if not (value > 0.0) or not math.isfinite(value):
        raise ValueError(f"{what} is {value}, expected finite positive")
    return value


def expert_source_names(layer: int, g: inv.Geometry) -> Iterator[str]:
    for expert in range(g.experts):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            base = f"model.layers.{layer}.mlp.experts.{expert}.{projection}."
            yield from (base + leaf for leaf in ("weight", "weight_scale", "weight_scale_2", "input_scale"))


def preflight_experts(reader: ShardReader, g: inv.Geometry) -> None:
    for layer in range(g.layers):
        metadata = reader.metadata(tuple(expert_source_names(layer, g)))
        for expert in range(g.experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                n, k = (g.hidden, g.intermediate) if projection == "down_proj" else (g.intermediate, g.hidden)
                base = f"model.layers.{layer}.mlp.experts.{expert}.{projection}."
                for leaf, shape, dtype in (("weight", (n, k // 2), "U8"),
                                           ("weight_scale", (n, k // _NVFP4_BLOCK), "F8_E4M3")):
                    actual = metadata[base + leaf]
                    if actual.shape != shape or actual.dtype != dtype:
                        raise ValueError(f"{base + leaf}: stored {actual.dtype} {actual.shape}, "
                                         f"expected {dtype} {shape}")
                for leaf in ("weight_scale_2", "input_scale"):
                    actual = metadata[base + leaf]
                    if math.prod(actual.shape) != 1 or actual.dtype not in ("BF16", "F16", "F32"):
                        raise ValueError(f"{base + leaf}: expected one floating-point scale")


def _projection(reader: ShardReader, layer: int, expert: int, projection: str):
    """One projection's codes, block scales, and ModelOpt's two multipliers."""
    base = f"model.layers.{layer}.mlp.experts.{expert}.{projection}."
    codes = reader.get(base + "weight")
    scales = reader.get(base + "weight_scale")
    if codes.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
        raise TypeError(f"{base}: expected uint8 codes and float8_e4m3fn scales")
    return (codes, scales.view(torch.uint8), _positive(reader.get(base + "weight_scale_2"), base + "weight_scale_2"),
            _positive(reader.get(base + "input_scale"), base + "input_scale"))


def build_gate_up(reader: ShardReader, layer: int, g: inv.Geometry):
    """One layer's stacked experts, **up first, gate second**, as the TRT-LLM runner reads them.

    ModelOpt's `weight_scale_2` is the weight's second level as a multiplier, which is what the
    engine's scale object holds; `input_scale` is the activation's dequantisation multiplier, so
    the runner's pre-rounding activation scale is its reciprocal and its epilogue alpha (which
    undoes both) their product. The runner carries one activation scale and one alpha per expert,
    so gate and up must agree on both.
    """
    rows = g.experts * 2 * g.intermediate
    codes = torch.empty((rows, g.hidden // 2), dtype=torch.uint8)
    scales = torch.empty((rows, g.hidden // _NVFP4_BLOCK), dtype=torch.uint8)
    second = torch.empty(2 * g.experts, dtype=torch.float32)
    act_scale = torch.empty(g.experts, dtype=torch.float32)
    alpha = torch.empty(g.experts, dtype=torch.float32)
    for expert in range(g.experts):
        halves = []
        for half, projection in enumerate(("up_proj", "gate_proj")):
            plane, scale_plane, weight_scale, input_scale = _projection(reader, layer, expert, projection)
            begin = (expert * 2 + half) * g.intermediate
            codes[begin:begin + g.intermediate] = plane
            scales[begin:begin + g.intermediate] = scale_plane
            second[expert * 2 + half] = weight_scale
            halves.append((weight_scale, input_scale))
        if halves[0] != halves[1]:
            raise ValueError(f"layer {layer} expert {expert}: gate and up disagree on their scales "
                             f"{halves}; the fused runner carries one of each per expert")
        weight_scale, input_scale = halves[0]
        act_scale[expert] = 1.0 / input_scale
        alpha[expert] = input_scale * weight_scale
    payload = encode_nvfp4(codes, scales, torch.tensor(1.0), (rows, g.hidden))
    return payload, second, act_scale, alpha


def build_down(reader: ShardReader, layer: int, g: inv.Geometry):
    rows = g.experts * g.hidden
    codes = torch.empty((rows, g.intermediate // 2), dtype=torch.uint8)
    scales = torch.empty((rows, g.intermediate // _NVFP4_BLOCK), dtype=torch.uint8)
    second = torch.empty(g.experts, dtype=torch.float32)
    act_scale = torch.empty(g.experts, dtype=torch.float32)
    alpha = torch.empty(g.experts, dtype=torch.float32)
    for expert in range(g.experts):
        plane, scale_plane, weight_scale, input_scale = _projection(reader, layer, expert, "down_proj")
        begin = expert * g.hidden
        codes[begin:begin + g.hidden] = plane
        scales[begin:begin + g.hidden] = scale_plane
        second[expert] = weight_scale
        act_scale[expert] = 1.0 / input_scale
        alpha[expert] = input_scale * weight_scale
    payload = encode_nvfp4(codes, scales, torch.tensor(1.0), (rows, g.intermediate))
    return payload, second, act_scale, alpha


def with_fp8_ple_table(specs, g: inv.Geometry):
    """Swap the GGUF IQ4_NL table spec for the host FP8 table. Experts are left alone."""
    if not g.ple_ngram:
        return specs
    fp8 = inv.ple_fp8_table_spec(g)
    return tuple(fp8 if getattr(spec, "name", None) == inv.PLE_TABLE_RESOURCE else spec for spec in specs)


def preflight_fused_experts(reader: ShardReader, g: inv.Geometry) -> None:
    for layer in range(g.layers):
        base = f"model.layers.{layer}.mlp.experts."
        keys = (
            base + "gate_up_proj.weight_packed",
            base + "gate_up_proj.weight_scale",
            base + "gate_up_proj.weight_global_scale",
            base + "down_proj.weight_packed",
            base + "down_proj.weight_scale",
            base + "down_proj.weight_global_scale",
        )
        metadata = reader.metadata(keys)
        expected = (
            (keys[0], (g.experts, 2 * g.intermediate, g.hidden // 2), ("U8",)),
            (keys[1], (g.experts, 2 * g.intermediate, g.hidden // _NVFP4_BLOCK), ("F8_E4M3",)),
            (keys[3], (g.experts, g.hidden, g.intermediate // 2), ("U8",)),
            (keys[4], (g.experts, g.hidden, g.intermediate // _NVFP4_BLOCK), ("F8_E4M3",)),
        )
        for name, shape, dtypes in expected:
            actual = metadata[name]
            if actual.shape != shape or actual.dtype not in dtypes:
                raise ValueError(f"{name}: stored {actual.dtype} {actual.shape}, expected {dtypes} {shape}")
        gu_gs = metadata[keys[2]]
        if gu_gs.shape not in ((g.experts, 2), (g.experts,)) or gu_gs.dtype not in ("F32", "BF16", "F16"):
            raise ValueError(f"{keys[2]}: unexpected global scale {gu_gs.dtype} {gu_gs.shape}")
        dn_gs = metadata[keys[5]]
        if dn_gs.shape != (g.experts,) or dn_gs.dtype not in ("F32", "BF16", "F16"):
            raise ValueError(f"{keys[5]}: unexpected global scale {dn_gs.dtype} {dn_gs.shape}")


def _positive_tensor(tensor: torch.Tensor, what: str) -> torch.Tensor:
    out = tensor.to(torch.float32)
    if not bool((torch.isfinite(out) & (out > 0.0)).all()):
        raise ValueError(f"{what}: contains non-positive or non-finite global scale")
    return out


def build_fused_gate_up(reader: ShardReader, layer: int, g: inv.Geometry):
    """Repack compressed-tensors `[gate; up]` fused experts into Lumenfold `[up; gate]` weights
    and `[gate, up]` second-level scales (`weight_scale_2 = 1 / weight_global_scale`)."""
    base = f"model.layers.{layer}.mlp.experts.gate_up_proj."
    packed = reader.get(base + "weight_packed")
    scales = reader.get(base + "weight_scale")
    global_scale = _positive_tensor(reader.get(base + "weight_global_scale"), base + "weight_global_scale")
    if packed.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
        raise TypeError(f"{base}: expected uint8 codes and float8_e4m3fn scales")
    # Source stores [gate (0..I); up (I..2I)]. SM120 kernels expect weight rows [up; gate]
    # and routed_gate_up_scale [2*e+0 = gate_scale_2, 2*e+1 = up_scale_2].
    codes_ug = torch.cat((packed[:, g.intermediate:, :], packed[:, :g.intermediate, :]), dim=1).contiguous()
    scales_ug = torch.cat((scales.view(torch.uint8)[:, g.intermediate:, :],
                           scales.view(torch.uint8)[:, :g.intermediate, :]), dim=1).contiguous()
    rows = g.experts * 2 * g.intermediate
    codes = codes_ug.reshape(rows, g.hidden // 2)
    scales_2d = scales_ug.reshape(rows, g.hidden // _NVFP4_BLOCK)
    second = torch.empty(2 * g.experts, dtype=torch.float32)
    if global_scale.ndim == 2 and global_scale.shape == (g.experts, 2):
        gs_gate = global_scale[:, 0]
        gs_up = global_scale[:, 1]
    elif global_scale.ndim == 1 and global_scale.shape == (g.experts,):
        gs_gate = global_scale
        gs_up = global_scale
    else:
        raise ValueError(f"{base}weight_global_scale: unexpected shape {tuple(global_scale.shape)}")
    second[0::2] = 1.0 / gs_gate
    second[1::2] = 1.0 / gs_up
    act_scale = torch.full((g.experts,), _COMPRESSED_TENSORS_ACT_SCALE, dtype=torch.float32)
    alpha = 0.5 * (second[0::2] + second[1::2]) / _COMPRESSED_TENSORS_ACT_SCALE
    payload = encode_nvfp4(codes, scales_2d, torch.tensor(1.0), (rows, g.hidden))
    return payload, second, act_scale, alpha


def build_fused_down(reader: ShardReader, layer: int, g: inv.Geometry):
    """Repack compressed-tensors fused down experts (`weight_scale_2 = 1 / weight_global_scale`).
    Uses synthetic down_act_scale=32.0 and alpha=weight_scale_2/32.0 so act_scale * alpha cancels exactly."""
    base = f"model.layers.{layer}.mlp.experts.down_proj."
    packed = reader.get(base + "weight_packed")
    scales = reader.get(base + "weight_scale")
    global_scale = _positive_tensor(reader.get(base + "weight_global_scale"), base + "weight_global_scale")
    if packed.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
        raise TypeError(f"{base}: expected uint8 codes and float8_e4m3fn scales")
    rows = g.experts * g.hidden
    codes = packed.contiguous().reshape(rows, g.intermediate // 2)
    scales_2d = scales.view(torch.uint8).contiguous().reshape(rows, g.intermediate // _NVFP4_BLOCK)
    second = (1.0 / global_scale.reshape(g.experts)).contiguous()
    act_scale = torch.full((g.experts,), _COMPRESSED_TENSORS_ACT_SCALE, dtype=torch.float32)
    alpha = (second / _COMPRESSED_TENSORS_ACT_SCALE).contiguous()
    payload = encode_nvfp4(codes, scales_2d, torch.tensor(1.0), (rows, g.intermediate))
    return payload, second, act_scale, alpha


def _parse_layer_range(spec: str | None, num_layers: int) -> tuple[int, int] | None:
    if not spec:
        return None
    parts = spec.strip().split("-", 1)
    if len(parts) != 2:
        raise ValueError(f"--ablation-layers must be START-END, got {spec!r}")
    lo, hi = int(parts[0]), int(parts[1])
    if lo < 0 or hi < lo or hi >= num_layers:
        raise ValueError(f"--ablation-layers {spec!r} out of range 0..{num_layers - 1}")
    return lo, hi


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_gguf_value(f, vtype: int) -> None:
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        etype, count = struct.unpack("<IQ", f.read(12))
        if etype in _GGUF_TYPE_SIZES:
            f.seek(_GGUF_TYPE_SIZES[etype] * count, 1)
        else:
            for _ in range(count):
                _skip_gguf_value(f, etype)
    elif vtype in _GGUF_TYPE_SIZES:
        f.seek(_GGUF_TYPE_SIZES[vtype], 1)
    else:
        raise ValueError(f"unsupported GGUF metadata value type {vtype}")


def _load_gguf_cvec(path: Path, hidden: int, num_layers: int,
                    default_strength: float) -> dict[int, tuple[torch.Tensor, float]]:
    import numpy as np
    with path.open("rb") as f:
        if f.read(4) != _GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        alignment = 32
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_gguf_value(f, vtype)
        infos: list[tuple[str, list[int], int, int]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ttype, offset))
        pos = f.tell()
        data_base = ((pos + alignment - 1) // alignment) * alignment
        out: dict[int, tuple[torch.Tensor, float]] = {}
        for name, dims, ttype, offset in infos:
            if not name.startswith("direction."):
                continue
            layer = int(name.split(".", 1)[1])
            if layer < 0 or layer >= num_layers:
                continue
            if ttype != _GGML_TYPE_F32 or dims != [hidden]:
                raise ValueError(f"{path}: {name} expected F32 [{hidden}], got type={ttype} dims={dims}")
            f.seek(data_base + offset)
            arr = np.frombuffer(f.read(hidden * 4), dtype=np.float32).copy()
            out[layer] = (torch.from_numpy(arr), default_strength)
    return out


def load_ablation_vectors(
    path: Path,
    *,
    hidden: int,
    num_layers: int,
    strength_override: float | None = None,
    layer_range: tuple[int, int] | None = None,
) -> dict[int, tuple[torch.Tensor, float]]:
    if strength_override is not None and (not math.isfinite(strength_override) or strength_override < 0.0):
        raise ValueError(f"--ablation-strength must be finite and >= 0, got {strength_override}")
    default_s = float(strength_override) if strength_override is not None else 1.0
    raw: dict[int, tuple[torch.Tensor, float]] = {}
    if path.suffix.lower() == ".gguf":
        raw = _load_gguf_cvec(path, hidden, num_layers, default_s)
    else:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as fh:
            keys = set(fh.keys())
            for layer in range(num_layers):
                candidates = (
                    (f"ablation/layers/{layer}/mlp/vector", f"ablation/layers/{layer}/mlp/strength"),
                    (f"layers.{layer}.mlp.ablation_vector", f"layers.{layer}.mlp.ablation_strength"),
                    (f"V.layers.{layer}.mlp.V", f"V.layers.{layer}.mlp.s"),
                )
                for vk, sk in candidates:
                    if vk in keys:
                        vec = fh.get_tensor(vk).to(torch.float32).reshape(-1)
                        if strength_override is not None:
                            strength = float(strength_override)
                        elif sk in keys:
                            strength = float(fh.get_tensor(sk).to(torch.float32).reshape(()))
                        else:
                            strength = 1.0
                        raw[layer] = (vec, strength)
                        break
    cleaned: dict[int, tuple[torch.Tensor, float]] = {}
    for layer, (vec, strength) in sorted(raw.items()):
        if layer_range is not None and not (layer_range[0] <= layer <= layer_range[1]):
            continue
        if vec.numel() != hidden:
            raise ValueError(f"ablation layer {layer}: expected {hidden} elements, got {vec.numel()}")
        if not bool(torch.isfinite(vec).all()):
            raise ValueError(f"ablation layer {layer}: non-finite values")
        norm = float(torch.linalg.vector_norm(vec))
        if not (norm > 1e-6 and math.isfinite(norm)):
            raise ValueError(f"ablation layer {layer}: degenerate norm={norm}")
        if not math.isfinite(strength) or strength < 0.0:
            raise ValueError(f"ablation layer {layer}: invalid strength {strength}")
        cleaned[layer] = ((vec / norm).contiguous(), float(strength))
    if not cleaned:
        raise ValueError(f"no usable ablation vectors loaded from {path}")
    return cleaned


class RoutedLayers:
    """Builds a layer's eight routed objects once and hands them out in inventory order."""

    def __init__(self, reader: ShardReader, g: inv.Geometry, quant_format: str = "modelopt") -> None:
        self.reader, self.g, self.quant_format = reader, g, quant_format
        self.layer: int | None = None
        self.objects: dict[str, object] = {}

    def payload(self, name: str) -> bytes:
        layer = int(name.split("/")[2])
        if layer != self.layer:
            prefix = f"text/layers/{layer}"
            self.objects = {}
            builders = (
                ((GATE_UP_SUFFIX, build_fused_gate_up), (DOWN_SUFFIX, build_fused_down))
                if self.quant_format == "compressed_tensors"
                else ((GATE_UP_SUFFIX, build_gate_up), (DOWN_SUFFIX, build_down))
            )
            for suffix, build in builders:
                payload, second, act_scale, alpha = build(self.reader, layer, self.g)
                self.objects.update({prefix + suffix: payload, prefix + suffix + "_scale": second,
                                     prefix + suffix + "_act_scale": act_scale,
                                     prefix + suffix + "_alpha": alpha})
            self.layer = layer
        value = self.objects.pop(name)
        return value if isinstance(value, bytes) else encode_direct(value, inv.FP32)


class MtpExperts:
    """The NextN head's routed experts as the logical matrices the W8 encoder quantises.

    Stacked as the GGUF path stacks them: gate then up within each expert, down per expert.
    FP8 block-scaled experts are dequantised first (`weight_scale_inv` multiplies its block).
    """

    def __init__(self, reader: ShardReader, g: inv.Geometry, quantization: str | None) -> None:
        self.reader, self.g, self.fp8 = reader, g, quantization == "FP8_PB_WO"
        names = getattr(reader, "weight_map", {})
        self.fused = (
            f"{MTP_EXPERTS}.gate_up_proj" in names and f"{MTP_EXPERTS}.down_proj" in names
        )

    def _leaves(self, expert: int, projection: str) -> tuple[str, ...]:
        base = f"{MTP_EXPERTS}.{expert}.{projection}."
        return (base + "weight", base + "weight_scale_inv") if self.fp8 else (base + "weight",)

    def _shape(self, projection: str) -> tuple[int, int]:
        g = self.g
        return (g.hidden, g.intermediate) if projection == "down_proj" else (g.intermediate, g.hidden)

    def preflight(self) -> None:
        if self.fused:
            if self.fp8:
                raise ValueError("fused MTP experts in this release are BF16, not block FP8")
            g = self.g
            metadata = self.reader.metadata([
                f"{MTP_EXPERTS}.gate_up_proj", f"{MTP_EXPERTS}.down_proj"])
            expected = {
                f"{MTP_EXPERTS}.gate_up_proj": (g.experts, 2 * g.intermediate, g.hidden),
                f"{MTP_EXPERTS}.down_proj": (g.experts, g.hidden, g.intermediate),
            }
            for name, shape in expected.items():
                actual = metadata[name]
                if actual.shape != shape or actual.dtype not in ("BF16", "F16", "F32"):
                    raise ValueError(
                        f"{name}: stored {actual.dtype} {actual.shape}, expected BF16 {shape}")
            return
        names = [leaf for expert in range(self.g.experts)
                 for projection in ("gate_proj", "up_proj", "down_proj")
                 for leaf in self._leaves(expert, projection)]
        metadata = self.reader.metadata(names)
        for expert in range(self.g.experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                rows, columns = self._shape(projection)
                leaves = self._leaves(expert, projection)
                expected = [(leaves[0], (rows, columns), "F8_E4M3" if self.fp8 else "BF16")]
                if self.fp8:
                    expected.append((leaves[1], (math.ceil(rows / _FP8_BLOCK), math.ceil(columns / _FP8_BLOCK)),
                                     None))
                for name, shape, dtype in expected:
                    actual = metadata[name]
                    if actual.shape != shape or (dtype and actual.dtype != dtype) or (
                            dtype is None and actual.dtype not in ("BF16", "F16", "F32")):
                        raise ValueError(f"{name}: stored {actual.dtype} {actual.shape}, expected {shape}")

    def _projection(self, expert: int, projection: str, device: torch.device) -> torch.Tensor:
        rows, columns = self._shape(projection)
        leaves = self._leaves(expert, projection)
        weight = self.reader.get(leaves[0]).to(device).to(torch.float32)
        if not self.fp8:
            return weight
        scale = self.reader.get(leaves[1]).to(device).to(torch.float32)
        if not bool(torch.isfinite(scale).all()):
            raise ValueError(f"{leaves[1]}: a block scale is not finite")
        blocks = scale.repeat_interleave(_FP8_BLOCK, 0)[:rows].repeat_interleave(_FP8_BLOCK, 1)[:, :columns]
        return weight * blocks

    def tensor(self, name: str, device: torch.device) -> torch.Tensor:
        g = self.g
        if self.fused:
            if name == MTP_ROUTED[0]:
                gate_up = self.reader.get(f"{MTP_EXPERTS}.gate_up_proj").to(device).to(torch.float32)
                return gate_up.reshape(g.experts * 2 * g.intermediate, g.hidden)
            down = self.reader.get(f"{MTP_EXPERTS}.down_proj").to(device).to(torch.float32)
            return down.reshape(g.experts * g.hidden, g.intermediate)
        if name == MTP_ROUTED[0]:
            out = torch.empty((g.experts * 2 * g.intermediate, g.hidden), dtype=torch.float32, device=device)
            for expert in range(g.experts):
                for half, projection in enumerate(("gate_proj", "up_proj")):
                    begin = (expert * 2 + half) * g.intermediate
                    out[begin:begin + g.intermediate] = self._projection(expert, projection, device)
            return out
        out = torch.empty((g.experts * g.hidden, g.intermediate), dtype=torch.float32, device=device)
        for expert in range(g.experts):
            out[expert * g.hidden:(expert + 1) * g.hidden] = self._projection(expert, "down_proj", device)
        return out


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------


def encode(tensor: torch.Tensor, spec, device: torch.device) -> bytes:
    if spec.format in _DIRECT:
        return encode_direct(tensor.to(_DIRECT[spec.format]), spec.format)
    if spec.format == inv.W8:
        return family_conversion.encode_tensor_payload(tensor, spec, device)
    raise ValueError(f"{spec.name}: nothing here encodes {spec.format}")



def _resolve_geometry(config: Mapping, *, ple_table_rows: int, token_domain: int) -> inv.Geometry:
    try:
        return inv.geometry_from_config(config, ple_table_rows=ple_table_rows, token_domain=token_domain)
    except ModuleNotFoundError as exc:
        if exc.name != "lumenfold.dsl":
            raise
    from copy import deepcopy
    from types import SimpleNamespace
    source = deepcopy(dict(config))
    text = source.get("text_config", source)
    schedule = tuple(text["layer_types"])
    rope = text.get("rope_parameters") or {}
    rotary = int(round(int(text["head_dim"]) * float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0)))))
    ple_ids = text.get("ple_layer_ids") or []
    heads = ((int(text["ngram_size"]) - 1) * int(text["heads_per_ngram"])) if ple_ids else 0
    head_dim = (int(text["ple_embed_dim"]) // heads) if heads else 0
    g = inv.Geometry(
        declared=SimpleNamespace(hf_config=source),
        layers=int(text["num_hidden_layers"]),
        hidden=int(text["hidden_size"]),
        intermediate=int(text["moe_intermediate_size"]),
        vocab=int(text["vocab_size"]),
        query_heads=int(text["num_attention_heads"]),
        kv_heads=int(text["num_key_value_heads"]),
        head_dim=int(text["head_dim"]),
        gdn_key_heads=int(text["linear_num_key_heads"]),
        gdn_key_head_dim=int(text["linear_key_head_dim"]),
        gdn_value_heads=int(text["linear_num_value_heads"]),
        gdn_value_head_dim=int(text["linear_value_head_dim"]),
        gdn_conv_kernel=int(text["linear_conv_kernel_dim"]),
        layer_types=schedule,
        rotary_dim=rotary,
        rms_epsilon=float(text["rms_norm_eps"]),
        rope_theta=float(rope.get("rope_theta", text.get("rope_theta", 10000000.0))),
        max_context=int(text["max_position_embeddings"]),
        mtp_layers=int(text.get("mtp_num_hidden_layers") or 0),
        token_domain=int(token_domain),
        experts=int(text["num_experts"]),
        experts_per_token=int(text["num_experts_per_tok"]),
        shared_intermediate=int(text["shared_expert_intermediate_size"]),
        hc_streams=int(text["hc_count"]),
        hc_low_rank=int(text["hc_lowrank"]),
        indexer_heads=int(text["indexer_n_heads"]),
        indexer_head_dim=int(text["indexer_head_dim"]),
        indexer_top_k=int(text["indexer_budget"]),
        indexer_block=int(text["indexer_compress_ratio"]),
        ple_layer=int(ple_ids[0]) - 1 if ple_ids else 0,
        ple_ngram=int(text["ngram_size"]) if ple_ids else 0,
        ple_heads_per_ngram=int(text["heads_per_ngram"]) if ple_ids else 0,
        ple_head_dim=head_dim,
        ple_conv_kernel=int(text["ple_conv_kernel_size"]) if ple_ids else 0,
        ple_table_rows=int(ple_table_rows) if ple_ids else 0,
        ple_eos_token=int(text.get("eos_token_id", 0)) if ple_ids else 0,
        ple_image_token=int(source.get("image_token_id", text.get("image_token_id", 0))) if ple_ids else 0,
    )
    geometry_block(g)
    return g

def convert(model_dir: str | Path, out_path: str | Path, *, device: str | None = None,
            mtp: bool = True, draft_head: bool = True,
            dflash_model: str | Path | None = None,
            ablation: str | Path | None = None,
            ablation_strength: float | None = None,
            ablation_layers: str | None = None,
            draft_head_ids: str | Path | None = None) -> Path:
    started = time.perf_counter()
    model_dir = Path(model_dir)
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = json.loads((model_dir / "config.json").read_text())
    mtp = mtp and int(text_config(config, mtp=True).get("mtp_num_hidden_layers") or 0) > 0
    text = text_config(config, mtp=mtp)
    layers = int(text.get("num_hidden_layers", 0))
    table_layer, quant_format = validate_quantization(config, layers)
    if mtp:
        validate_mtp(text)

    with ShardReader.for_directory(model_dir) as reader:
        ple_layers = [i - 1 for i in text.get("ple_layer_ids") or []]
        if ple_layers != ([table_layer] if table_layer >= 0 else []):
            raise ValueError("the FP8 n-gram table must sit on the configured PLE layer")
        table = None
        if ple_layers:
            parts = text.get("split_ngram_parts")
            if isinstance(parts, bool) or not isinstance(parts, int) or parts <= 0:
                raise ValueError("config.split_ngram_parts must name the n-gram table's shard count")
            heads = (text["ngram_size"] - 1) * text["heads_per_ngram"]
            table = NgramTable(reader, ple_layers[0], parts, text["ple_embed_dim"] // heads)
        if isinstance(config.get("vision_config"), dict) and "vision_config" not in text:
            text = {**text, "vision_config": config["vision_config"]}
        g = _resolve_geometry(text, ple_table_rows=table.rows if table else 0,
                              token_domain=tokenizer_domain(model_dir))
        if g.hidden % _NVFP4_BLOCK or g.intermediate % _NVFP4_BLOCK:
            raise ValueError("routed NVFP4 requires hidden and expert widths divisible by 16")
        dflash_plan = q4_dflash.prepare(dflash_model, g) if dflash_model is not None else None
        tensor_specs, object_specs = inv.active_specs(geometry=g, vision=bool(__import__('lumenfold.serve.convert.common.qwen3_5', fromlist=['vision_tower']).vision_tower(g)), mtp=mtp)
        tensor_specs = w8_mixer_specs(routed_nvfp4_specs(tensor_specs, g))
        object_specs = w8_mixer_specs(routed_nvfp4_specs(object_specs, g))
        if dflash_plan is not None:
            tensor_specs += dflash_plan.specs
            object_specs += dflash_plan.specs
        # The shortlist serves speculation (both MTP and DFlash with --lm-head-draft).
        if (mtp or dflash_plan is not None) and draft_head and draft_head_ids is not None:
            import numpy as _np
            from types import SimpleNamespace as _NS
            _ids = _np.fromfile(str(draft_head_ids), dtype="<i4")
            if _ids.size != g.draft_vocab or len(set(_ids.tolist())) != g.draft_vocab:
                raise ValueError(f"--draft-head-ids expected {g.draft_vocab} unique int32 ids, got {_ids.size}")
            if int(_ids.min()) < 0 or int(_ids.max()) >= g.token_domain:
                raise ValueError(f"--draft-head-ids out of token_domain 0..{g.token_domain-1}")
            draft = shortlist.DraftHeadContext(n=g.draft_vocab, selected=_ids, ranking=Path(draft_head_ids), tokenizer=model_dir, force_include=())
        else:
            draft = shortlist.compute_shortlist(shortlist.DEFAULT_RANKING, model_dir, geometry=g) \
                if (mtp or dflash_plan is not None) and draft_head else None
        if draft is not None:
            tensor_specs += draft_head_specs(g)
            object_specs += draft_head_specs(g)
        ablation_map: dict[int, tuple[torch.Tensor, float]] = {}
        ablation_range = _parse_layer_range(ablation_layers, g.layers)
        if ablation is not None:
            ablation_map = load_ablation_vectors(
                Path(ablation),
                hidden=g.hidden,
                num_layers=g.layers,
                strength_override=ablation_strength,
                layer_range=ablation_range,
            )
            ablation_specs = []
            for alayer in sorted(ablation_map):
                ablation_specs.append(
                    TensorSpec(f"ablation/layers/{alayer}/mlp/vector", (g.hidden,), inv.FP32, inv.CONTIGUOUS_LAYOUT)
                )
                ablation_specs.append(
                    TensorSpec(f"ablation/layers/{alayer}/mlp/strength", (), inv.FP32, inv.CONTIGUOUS_LAYOUT)
                )
            tensor_specs += tuple(ablation_specs)
            object_specs += tuple(ablation_specs)
        object_specs = with_fp8_ple_table(object_specs, g)
        draft_vocab = g.draft_vocab if draft is not None else 0

        recipes = {item.object_name: item
                   for item in build_recipes(g) + (build_mtp_recipes(g) if mtp else ())}
        unit_offset = unit_offset_objects(g)
        hashes = table.hash_words(g.ple_ngram, g.ple_heads) if table else {}
        draft_experts = MtpExperts(reader, g, mtp_expert_quantization(config)) if mtp else None
        planned = set(recipes) | set(hashes) | {inv.PLE_FP8_TABLE_RESOURCE} | (set(MTP_ROUTED) if mtp else set())
        if dflash_plan is not None:
            planned |= set(dflash_plan.recipes)
        if draft is not None:
            planned |= {spec.name for spec in draft_head_specs(g)}
        if ablation_map:
            for alayer in ablation_map:
                planned.add(f"ablation/layers/{alayer}/mlp/vector")
                planned.add(f"ablation/layers/{alayer}/mlp/strength")
        stray = [s.name for s in tensor_specs if s.name not in planned and not is_routed_object(s.name)]
        if stray or not unit_offset <= set(recipes):
            raise ValueError(f"objects with no source: {stray[:8]}")
        preflight = preflight_source_reader(reader, tuple(recipes.values()))
        if quant_format == "compressed_tensors":
            preflight_fused_experts(reader, g)
        else:
            preflight_experts(reader, g)
        if draft_experts:
            draft_experts.preflight()
        print(f"preflight: {preflight.source_tensor_count} dense sources, "
              f"{g.layers} layers of {g.experts} NVFP4 experts, "
              f"n-gram table {g.ple_table_rows} rows, "
              f"NextN head {'converted' if mtp else 'left out'}, "
              f"draft head {'of ' + str(g.draft_vocab) + ' rows' if draft is not None else 'left out'}"
              + (f" (ranking {'matched' if draft.ranking is not None else 'not attested: token-id order'})"
                 if draft is not None else ""), flush=True)

        # A text-only artifact must not offer pixels: the processor configs the release ships
        # stay out, and the engine then refuses `--vision` against it.
        frontend = family_conversion.load_resources(model_dir, inv.RESOURCE_SPECS)
        keep_pixels = any(spec.name == "vision/patch_embedding" for spec in tensor_specs)
        resources = {item.name: item.data for item in frontend
                     if keep_pixels or not item.name.endswith("preprocessor_config.json")}
        plan = family_conversion.build_object_plan(object_specs, resources)
        routed = RoutedLayers(reader, g, quant_format=quant_format)
        specs = list(plan.specs)
        print(f"converting {len(specs)} objects to {output}", flush=True)
        from lumenfold.serve.convert.common.qwen3_5 import vision_geometry_block
        dflash_ctx = ShardReader.for_directory(dflash_model) if dflash_plan is not None else None
        try:
            if dflash_ctx is not None:
                dflash_reader = dflash_ctx.__enter__()
                q4_dflash.preflight(dflash_reader, dflash_plan)
            else:
                dflash_reader = None
            with ArtifactWriter(
                output,
                ArtifactIdentity(inv.MODEL_ID, WEIGHTS_ID, architecture="qwen4exp"),
                plan.specs,
                geometry=geometry_block(g, draft_vocab=draft_vocab),
                layer_types=g.layer_types,
                vision_geometry=vision_geometry_block(config, text_hidden=g.hidden) if keep_pixels else None,
                dflash_geometry=dflash_plan.geometry_block if dflash_plan is not None else None,
                dflash_target_layers=dflash_plan.target_layers if dflash_plan is not None else None,
            ) as writer:
                for index, spec in enumerate(specs, start=1):
                    t0 = time.perf_counter()
                    if spec.name in resources:
                        payload = resources[spec.name]
                    elif spec.name == inv.PLE_FP8_TABLE_RESOURCE:
                        payload = table.payload(target)
                    elif spec.name in hashes:
                        payload = hashes[spec.name]
                    elif spec.name.startswith("ablation/layers/"):
                        parts = spec.name.split("/")
                        alayer = int(parts[2])
                        avec, astr = ablation_map[alayer]
                        if parts[4] == "vector":
                            payload = encode_direct(avec, inv.FP32)
                        else:
                            payload = encode_direct(torch.tensor(astr, dtype=torch.float32), inv.FP32)
                    elif is_routed_object(spec.name):
                        payload = routed.payload(spec.name)
                    elif spec.name in MTP_ROUTED:
                        tensor = draft_experts.tensor(spec.name, target)
                        payload = encode(tensor, spec, target)
                        del tensor
                    elif dflash_plan is not None and spec.name in dflash_plan.recipes:
                        payload = q4_dflash.encode_object(dflash_plan, dflash_reader, spec, target)
                    elif spec.name == shortlist.DRAFT_HEAD_TOKEN_IDS_OBJECT:
                        payload = encode(shortlist.materialize_draft_head_token_ids(draft), spec, target)
                    elif spec.name == shortlist.DRAFT_HEAD_OBJECT:
                        head = materialize_recipe(recipes["text/output_head"], reader)
                        tensor = shortlist.materialize_draft_head(head, draft)
                        del head
                        payload = family_conversion.encode_tensor_payload(tensor, spec, target)
                        del tensor
                    else:
                        tensor = materialize_recipe(recipes[spec.name], reader)
                        if spec.name in unit_offset:
                            tensor = tensor.to(torch.float32) + 1.0
                        payload = encode(tensor, spec, target)
                        del tensor
                    writer.write(spec.name, payload)
                    del payload
                    if index % 50 == 0 or index == len(specs):
                        print(f"[{index}/{len(specs)}] {spec.name} ({time.perf_counter() - t0:.1f}s)", flush=True)
        finally:
            if dflash_ctx is not None:
                dflash_ctx.__exit__(None, None, None)

    recipe_id = (
        "qwen4exp-compressed-tensors-nvfp4-v1"
        if quant_format == "compressed_tensors"
        else RECIPE_ID
    )
    report = {
        "recipe_id": recipe_id,
        "quant_format": quant_format,
        "model_id": inv.MODEL_ID,
        "weights_id": WEIGHTS_ID,
        "geometry": geometry_block(g, draft_vocab=draft_vocab),
        "layer_types": list(g.layer_types),
        "draft_head": None if draft is None else {
            "rows": g.draft_vocab,
            "ranking": str(draft.ranking) if draft.ranking is not None else None,
        },
        "source": str(model_dir),
        "device": str(target),
        "elapsed_seconds": time.perf_counter() - started,
        "bytes": output.stat().st_size,
        "objects": len(specs),
    }
    if ablation_map:
        report["ablation"] = {
            "source": str(ablation),
            "layers": sorted(ablation_map),
            "strength_override": ablation_strength,
        }
    if dflash_plan is not None:
        report["dflash"] = {
            "model": str(dflash_model),
            "geometry": dflash_plan.geometry_block,
            "target_layers": list(dflash_plan.target_layers),
        }
    Path(str(output) + ".conversion.json").write_text(json.dumps(report, indent=2))
    print(f"conversion finished in {report['elapsed_seconds']:.0f} s -> {output} "
          f"({report['bytes'] / 1e9:.2f} GB)", flush=True)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="the release's directory (config.json, shards)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=None, help="where the dense quantisers run")
    # The ingest path asks every converter the same way; this one never converts either.
    parser.add_argument("--no-vision", action="store_true", help="accepted; the tower is never converted")
    parser.add_argument("--no-mtp", action="store_true", help="leave the NextN draft head out")
    parser.add_argument("--no-draft-head", action="store_true",
                        help="leave the shortlist head for --lm-head-draft out")
    parser.add_argument("--dflash-model", type=Path, default=None,
                        help="matching DFlash / DFlash 2 drafter checkpoint")
    parser.add_argument("--ablation", type=Path, default=None,
                        help="optional FP32 control vector (.gguf or .safetensors)")
    parser.add_argument("--ablation-strength", type=float, default=None,
                        help="override ablation strength s for all embedded layers")
    parser.add_argument("--ablation-layers", default=None,
                        help="optional inclusive layer range START-END (e.g. 10-34)")
    parser.add_argument("--draft-head-ids", type=Path, default=None,
                        help="optional precomputed int32[draft_vocab] frequency-ranked token IDs")
    args = parser.parse_args(argv)
    convert(args.model, args.out, device=args.device, mtp=not args.no_mtp,
            draft_head=not args.no_draft_head, dflash_model=args.dflash_model,
            ablation=args.ablation, ablation_strength=args.ablation_strength,
            ablation_layers=args.ablation_layers, draft_head_ids=args.draft_head_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
