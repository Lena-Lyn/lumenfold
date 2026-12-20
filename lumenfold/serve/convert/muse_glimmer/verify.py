"""Compact 5-stage integrity verifier for converted Muse-Glimmer-1.5 .lumenfold artifacts.

Checks:
  1. Container & directory readability + every object payload length matches plan.
  2. Geometry, identity, metadata, layer_types, DFlash-2 tap indices, and frontend configs.
  3. Byte-for-byte independent reverse round-trip of NVFP4 (W4A4 + reciprocal divisors) and
     NVFP4_A16 (bit-exact weight_scale_2) tensors against source safetensors.
  4. Strict zero-row padding check on rows [202048:202112] of embed/head/selector codebooks.
  5. Exact Vision MXFP8 -> BF16 check (spot layers) and OpenUncensored ablation vectors.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import torch
from safetensors import safe_open

from lumenfold.serve.artifact import Artifact
from lumenfold.serve.artifact.layouts import (
    block_scale_geometry,
    decode_direct,
    decode_nvfp4_words,
    dequantize_mxfp8_words,
)

TEXT_PREFIX = "model.language_model."
VISION_PREFIX = "model.vision_tower."


def _open_index(directory: Path) -> dict[str, Path]:
    idx = directory / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text())["weight_map"]
        return {k: directory / v for k, v in wm.items()}
    single = directory / "model.safetensors"
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


def _u8(handle, key: str) -> torch.Tensor:
    t = handle.get_tensor(key)
    return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def _read_bytes(art: Artifact, name: str) -> bytes:
    mv = art.payload(name)
    try:
        return bytes(mv)
    finally:
        mv.release()


def _decode(art: Artifact, name: str, fmt: str, shape: tuple[int, ...]) -> torch.Tensor:
    return decode_direct(_read_bytes(art, name), fmt, shape)


def _check_nvfp4_object(
    art: Artifact, name: str, handles: dict, wmap: dict, src_prefix: str,
    *, w4a4: bool, token_rows: int | None = None
) -> None:
    obj = art.find(name)
    n, k = obj.shape
    geom = block_scale_geometry(obj.format, (n, k))
    payload = _read_bytes(art, name)
    if len(payload) != geom.payload_bytes:
        raise AssertionError(f"{name}: payload len {len(payload)} != {geom.payload_bytes}")
    codes, scales, _trailing = decode_nvfp4_words(payload, (n, k))

    def get_t(suffix: str) -> torch.Tensor:
        key = src_prefix + suffix
        return handles[wmap[key]].get_tensor(key)

    def get_u8(suffix: str) -> torch.Tensor:
        t = get_t(suffix)
        return t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t

    src_codes = get_u8(".weight")
    src_scales = get_u8(".weight_scale")
    src_s2_t = get_t(".weight_scale_2").to(torch.float32).reshape(1)
    src_s2 = float(src_s2_t[0])
    src_n = src_codes.shape[0]
    if token_rows is not None and src_n != token_rows:
        raise AssertionError(f"{name}: source rows {src_n} != token_domain {token_rows}")
    if not torch.equal(codes[:src_n], src_codes):
        raise AssertionError(f"{name}: NVFP4 E2M1 codes mismatch vs source")
    if not torch.equal(scales[:src_n], src_scales):
        raise AssertionError(f"{name}: NVFP4 UE4M3 block scales mismatch vs source (after unswizzle)")
    if src_n < n:
        if bool((codes[src_n:] != 0).any()) or bool((scales[src_n:] != 0).any()):
            raise AssertionError(f"{name}: zero-row padding rows [{src_n}:{n}] contain nonzero bytes")
    tail_bytes = payload[geom.weight_divisor_offset :]
    stored_word = struct.unpack("<f", tail_bytes)[0]
    if w4a4:
        expected_w_div = struct.unpack("<f", struct.pack("<f", 1.0 / src_s2))[0]
        if stored_word != expected_w_div:
            raise AssertionError(f"{name}: weight_scale_divisor {stored_word} != {expected_w_div}")
        src_in = float(get_t(".input_scale").to(torch.float32).reshape(()))
        expected_i_div = struct.unpack("<f", struct.pack("<f", 1.0 / src_in))[0]
        stored_i_div = struct.unpack("<f", _read_bytes(art, name + "/input_scale_divisor"))[0]
        if stored_i_div != expected_i_div:
            raise AssertionError(f"{name}/input_scale_divisor {stored_i_div} != {expected_i_div}")
    else:
        src_s2_bytes = src_s2_t.view(torch.uint8).numpy().tobytes()
        if tail_bytes != src_s2_bytes:
            raise AssertionError(f"{name}: NVFP4_A16 weight_scale_2 bits differ from source")


def verify_artifact(
    artifact_path: str | Path,
    model_dir: str | Path,
    *,
    drafter_dir: str | Path | None = None,
    ablation_path: str | Path | None = None,
    ablation_strength: float | None = None,
) -> dict:
    apath = Path(artifact_path).resolve()
    mdir = Path(model_dir).resolve()
    cfg = json.loads((mdir / "config.json").read_text())
    tc = cfg["text_config"]
    wmap = _open_index(mdir)
    handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in set(wmap.values())}

    stats = {"nvfp4_w4a4": 0, "nvfp4_a16": 0, "padded_checked": 0, "vision_mxfp8": 0, "ablation": 0}
    try:
        with Artifact.open(apath) as art:
            # Stage 1: Container & identity check.
            if art.identity.architecture != "muse_glimmer" or art.identity.weights_id != "nvfp4-mixed":
                raise AssertionError(f"unexpected identity: {art.identity}")
            # Stage 2: Metadata & geometry parity.
            g = art.geometry
            tok_n = int(tc["vocab_size"])
            out_n = int(g["output_rows"])
            if out_n % 128 != 0 or out_n < tok_n:
                raise AssertionError(f"output_rows {out_n} not 128-aligned for token_domain {tok_n}")
            if int(g["token_domain"]) != tok_n:
                raise AssertionError("token_domain mismatch")
            if int(g["residual_fp32"]) != 0:
                raise AssertionError(f"residual_fp32 must be 0, got {g['residual_fp32']}")
            if int(g["max_context"]) != int(tc["max_position_embeddings"]):
                raise AssertionError(f"max_context {g['max_context']} != {tc['max_position_embeddings']}")
            expected_attn_scale = float(tc["qk_scale_factor"]) / math.sqrt(int(tc["head_dim"]))
            if abs(float(g["attention_scale"]) - expected_attn_scale) > 1e-6:
                raise AssertionError("attention_scale mismatch")
            if list(art.layer_types) != list(tc["layer_types"]):
                raise AssertionError("layer_types mismatch")
            tok_cfg = json.loads(_read_bytes(art, "frontend/tokenizer_config.json"))
            if (tok_cfg.get("response_template") or {}).get("type") != "muse_glimmer":
                raise AssertionError("missing response_template.type == muse_glimmer")

            # Stage 3 & 4: Byte-level NVFP4 round-trip & zero-row padding check.
            for name, src in (
                ("text/token_embedding", TEXT_PREFIX + "embed_tokens"),
                ("text/output_head", "lm_head"),
            ):
                _check_nvfp4_object(art, name, handles, wmap, src, w4a4=False, token_rows=tok_n)
                stats["nvfp4_a16"] += 1
                stats["padded_checked"] += 1
            for i in range(int(g["layers"])):
                lp, op = f"{TEXT_PREFIX}layers.{i}.", f"text/layers/{i}/"
                for dst_role, src_role in (
                    ("attention/query", "self_attn.q_proj"),
                    ("attention/key", "self_attn.k_proj"),
                    ("attention/value", "self_attn.v_proj"),
                    ("attention/gate", "self_attn.gate_proj"),
                    ("attention/output", "self_attn.o_proj"),
                ):
                    _check_nvfp4_object(art, op + dst_role, handles, wmap, lp + src_role, w4a4=False)
                    stats["nvfp4_a16"] += 1
                for dst_role, src_role in (
                    ("mlp/gate", "mlp.gate_proj"),
                    ("mlp/up", "mlp.up_proj"),
                    ("mlp/down", "mlp.down_proj"),
                ):
                    _check_nvfp4_object(art, op + dst_role, handles, wmap, lp + src_role, w4a4=True)
                    stats["nvfp4_w4a4"] += 1

            # Check folded norm spot parity (layer 0 & final_norm).
            l0_in = _decode(art, "text/layers/0/input_norm", "BF16", (int(g["hidden"]),))
            src_in = handles[wmap[TEXT_PREFIX + "layers.0.input_layernorm.weight"]].get_tensor(
                TEXT_PREFIX + "layers.0.input_layernorm.weight"
            )
            if not torch.equal(l0_in, (1.0 + src_in.to(torch.float32)).to(torch.bfloat16)):
                raise AssertionError("layer 0 input_norm does not match (1 + w) BF16 fold")
            fn = _decode(art, "text/final_norm", "BF16", (int(g["hidden"]),))
            src_fn = handles[wmap[TEXT_PREFIX + "norm.weight"]].get_tensor(TEXT_PREFIX + "norm.weight")
            if not torch.equal(fn, src_fn.to(torch.bfloat16)):
                raise AssertionError("final_norm mismatch vs uncentered source")

            # Stage 5a: Vision MXFP8 -> BF16 & fc1 NVFP4_A16.
            if art.vision_geometry:
                vg = art.vision_geometry
                vh, vm = int(vg["hidden"]), int(vg["intermediate"])
                p_cfg = json.loads(_read_bytes(art, "frontend/preprocessor_config.json"))
                if not p_cfg.get("muse_glimmer"):
                    raise AssertionError("preprocessor_config.json missing muse_glimmer flag")
                for i in range(int(vg["layers"])):
                    _check_nvfp4_object(
                        art, f"vision/layers/{i}/mlp/fc1", handles, wmap,
                        f"{VISION_PREFIX}layers.{i}.mlp.fc1", w4a4=False,
                    )
                    stats["nvfp4_a16"] += 1
                    if i in (0, int(vg["layers"]) // 2, int(vg["layers"]) - 1):
                        for dst_role, src_role, sh in (
                            ("attention/query", "attn.q_proj", (vh, vh)),
                            ("attention/key", "attn.k_proj", (vh, vh)),
                            ("attention/value", "attn.v_proj", (vh, vh)),
                            ("attention/output", "attn.proj", (vh, vh)),
                            ("mlp/fc2", "mlp.fc2", (vh, vm)),
                        ):
                            sp = f"{VISION_PREFIX}layers.{i}.{src_role}"
                            expected = dequantize_mxfp8_words(
                                _u8(handles[wmap[sp + ".weight"]], sp + ".weight"),
                                _u8(handles[wmap[sp + ".weight_scale_inv"]], sp + ".weight_scale_inv"),
                                32,
                            ).to(torch.bfloat16)
                            got = _decode(art, f"vision/layers/{i}/{dst_role}", "BF16", sh)
                            if not torch.equal(got, expected):
                                raise AssertionError(f"vision/layers/{i}/{dst_role}: MXFP8->BF16 mismatch")
                            stats["vision_mxfp8"] += 1

            # Stage 5b: DFlash-2 drafter round-trip & padded codebooks.
            if drafter_dir is not None:
                ddir = Path(drafter_dir).resolve()
                dcfg = json.loads((ddir / "config.json").read_text())
                expected_taps = [int(x) for x in dcfg["dflash_config"]["target_layer_ids"]]
                if list(art.dflash_target_layers) != expected_taps:
                    raise AssertionError(f"dflash_target_layers {art.dflash_target_layers} != {expected_taps}")
                dmap = _open_index(ddir)
                dhandles = {p: safe_open(str(p), framework="pt", device="cpu") for p in set(dmap.values())}
                try:
                    _check_nvfp4_object(art, "dflash/feature_projection", dhandles, dmap, "fc", w4a4=False)
                    stats["nvfp4_a16"] += 1
                    for i in range(int(dcfg["num_hidden_layers"])):
                        lp, op = f"layers.{i}.", f"dflash/layers/{i}/"
                        for dst_role, src_role in (
                            ("attention/query", "self_attn.q_proj"),
                            ("attention/key", "self_attn.k_proj"),
                            ("attention/value", "self_attn.v_proj"),
                            ("attention/output", "self_attn.o_proj"),
                            ("mlp/gate", "mlp.gate_proj"),
                            ("mlp/up", "mlp.up_proj"),
                            ("mlp/down", "mlp.down_proj"),
                        ):
                            _check_nvfp4_object(art, op + dst_role, dhandles, dmap, lp + src_role, w4a4=False)
                            stats["nvfp4_a16"] += 1
                    rank = int(dcfg["dflash_config"]["selector_rank"])
                    for role in ("predecessor_codebook", "successor_codebook"):
                        got = _decode(art, f"dflash/selector/{role}", "BF16", (out_n, rank))
                        src = dhandles[dmap[f"candidate_selector.{role}"]].get_tensor(f"candidate_selector.{role}")
                        if not torch.equal(got[:tok_n], src.to(torch.bfloat16)):
                            raise AssertionError(f"dflash/selector/{role} mismatch")
                        if bool((got[tok_n:] != 0).any()):
                            raise AssertionError(f"dflash/selector/{role}: nonzero padding rows")
                        stats["padded_checked"] += 1
                finally:
                    dhandles.clear()

            # Stage 5c: OpenUncensored ablation vectors & strengths.
            if ablation_path is not None:
                with safe_open(str(ablation_path), framework="pt", device="cpu") as af:
                    for i in range(int(g["layers"])):
                        for dst_kind, src_kind in (("attention", "attn"), ("mlp", "mlp")):
                            got_v = _decode(art, f"ablation/layers/{i}/{dst_kind}/vector", "FP32", (int(g["hidden"]),))
                            src_v = af.get_tensor(f"V.layers.{i}.{src_kind}.V").to(torch.float32).reshape(-1)
                            norm = float(torch.linalg.vector_norm(src_v))
                            exp_v = src_v / norm
                            if not torch.allclose(got_v, exp_v, atol=1e-6, rtol=0.0):
                                raise AssertionError(f"ablation vector mismatch at layer {i} {dst_kind}")
                            got_s = struct.unpack("<f", _read_bytes(art, f"ablation/layers/{i}/{dst_kind}/strength"))[0]
                            exp_s = float(ablation_strength) if ablation_strength is not None else float(
                                af.get_tensor(f"V.layers.{i}.{src_kind}.s").to(torch.float32).reshape(())
                            )
                            if abs(got_s - exp_s) > 1e-6:
                                raise AssertionError(f"ablation strength mismatch at layer {i} {dst_kind}: {got_s} != {exp_s}")
                            stats["ablation"] += 1
    finally:
        handles.clear()
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--drafter")
    p.add_argument("--ablation")
    p.add_argument("--ablation-strength", type=float)
    args = p.parse_args()
    stats = verify_artifact(
        args.artifact, args.model,
        drafter_dir=args.drafter,
        ablation_path=args.ablation,
        ablation_strength=args.ablation_strength,
    )
    print("VERIFY OK:", json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
