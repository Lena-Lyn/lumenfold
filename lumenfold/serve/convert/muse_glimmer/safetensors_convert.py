"""Convert Meta Muse-Glimmer-1.5-30B ModelOpt MIXED_PRECISION safetensors (+ DFlash-2 + ablation).

Preserves Meta's QAD NVFP4 (W4A4 MLPs with calibrated static input scales) and W4A16_NVFP4
(attention, embeddings, lm_head, vision fc1, DFlash-2 linears) bit-for-bit without re-quantization.
Zero-row pads embed_tokens, lm_head, and DFlash-2 selector codebooks from 202,048 -> 202,112 so
every NVFP4/Marlin matrix satisfies N % 128 == 0. Converts vision MXFP8 (group_size=32, E8M0) to
lossless BF16 so `--vision --offload-vision` works out of the box with zero visual degradation.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Iterator

import torch
from safetensors import safe_open

from lumenfold.serve.artifact import (
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorSpec,
)
from lumenfold.serve.artifact.geometry import validate_dflash_geometry, validate_resolved_geometry
from lumenfold.serve.artifact.layouts import (
    BLOCKSCALE_K16_M128X4_V1,
    CONTIGUOUS_LE_V1,
    dequantize_mxfp8_words,
    encode_direct,
    encode_nvfp4,
    encode_nvfp4_a16,
)

TEXT_PREFIX = "model.language_model."
VISION_PREFIX = "model.vision_tower."
TILE_ROWS = 128


def _pad128(n: int) -> int:
    return ((n + TILE_ROWS - 1) // TILE_ROWS) * TILE_ROWS


def _positive_scalar_f32(t: torch.Tensor, name: str) -> float:
    if t.numel() != 1:
        raise ValueError(f"{name}: expected 1 element, got shape {tuple(t.shape)}")
    v = float(t.to(torch.float32).reshape(()))
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name}: expected finite positive scalar, got {v}")
    return v


def _fp32_word_bytes(value: float, name: str) -> bytes:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name}: expected finite positive FP32 value, got {value}")
    return struct.pack("<f", value)


class _SafetensorsStore:
    """Lazy multi-shard safetensors reader supporting raw uint8 views of F8_E4M3 tensors."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        index_path = self.dir / "model.safetensors.index.json"
        if index_path.is_file():
            wm = json.loads(index_path.read_text())["weight_map"]
            self.weight_map: dict[str, Path] = {k: self.dir / v for k, v in wm.items()}
        else:
            single = self.dir / "model.safetensors"
            if single.is_file():
                with safe_open(str(single), framework="pt", device="cpu") as f:
                    self.weight_map = {k: single for k in f.keys()}
            else:
                self.weight_map = {}
                for shard in sorted(self.dir.glob("*.safetensors")):
                    with safe_open(str(shard), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            self.weight_map[k] = shard
        if not self.weight_map:
            raise ValueError(f"{self.dir}: no safetensors weights found")
        self._handles: dict[Path, object] = {}
        self.shards = tuple(sorted(set(self.weight_map.values())))
        self.headers: dict[str, tuple[tuple[int, ...], str]] = {}
        for shard in self.shards:
            with shard.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hdr_len))
            for k, info in hdr.items():
                if k != "__metadata__":
                    self.headers[k] = (tuple(info["shape"]), str(info["dtype"]))

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _open(self, path: Path):
        h = self._handles.get(path)
        if h is None:
            h = safe_open(str(path), framework="pt", device="cpu")
            self._handles[path] = h
        return h

    def get(self, name: str) -> torch.Tensor:
        path = self.weight_map[name]
        return self._open(path).get_tensor(name)

    def get_u8(self, name: str) -> torch.Tensor:
        t = self.get(name)
        if t.dtype == torch.uint8:
            return t
        if t.dtype == torch.float8_e4m3fn:
            return t.view(torch.uint8)
        raise TypeError(f"{name}: expected U8 or F8_E4M3 tensor, got {t.dtype}")

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> "_SafetensorsStore":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _pad_nvfp4_rows(
    codes: torch.Tensor, scales_u8: torch.Tensor, target_rows: int, name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, half_k = codes.shape
    if target_rows < rows:
        raise ValueError(f"{name}: target_rows {target_rows} < source rows {rows}")
    if target_rows == rows:
        return codes, scales_u8
    pad = target_rows - rows
    pad_codes = torch.zeros((pad, half_k), dtype=torch.uint8)
    pad_scales = torch.zeros((pad, scales_u8.shape[1]), dtype=torch.uint8)
    return torch.cat((codes, pad_codes), dim=0), torch.cat((scales_u8, pad_scales), dim=0)


def _pad_bf16_rows(t: torch.Tensor, target_rows: int, name: str) -> torch.Tensor:
    rows, cols = t.shape
    if target_rows < rows:
        raise ValueError(f"{name}: target_rows {target_rows} < source rows {rows}")
    if target_rows == rows:
        return t
    pad = torch.zeros((target_rows - rows, cols), dtype=t.dtype)
    return torch.cat((t, pad), dim=0)


def _encode_nvfp4_a16_from_store(
    store: _SafetensorsStore, prefix: str, logical_shape: tuple[int, int],
    *, pad_rows_to: int | None = None
) -> bytes:
    n_src, k = logical_shape
    n = pad_rows_to if pad_rows_to is not None else n_src
    codes = store.get_u8(prefix + ".weight")
    scales = store.get_u8(prefix + ".weight_scale")
    scale2 = store.get(prefix + ".weight_scale_2")
    if tuple(codes.shape) != (n_src, k // 2):
        raise ValueError(f"{prefix}.weight: expected {(n_src, k // 2)}, got {tuple(codes.shape)}")
    if tuple(scales.shape) != (n_src, k // 16):
        raise ValueError(f"{prefix}.weight_scale: expected {(n_src, k // 16)}, got {tuple(scales.shape)}")
    if scale2.dtype != torch.float32 or scale2.numel() != 1:
        raise ValueError(f"{prefix}.weight_scale_2: expected FP32 scalar, got {scale2.dtype} {tuple(scale2.shape)}")
    scale2_val = _positive_scalar_f32(scale2, prefix + ".weight_scale_2")
    if pad_rows_to is not None:
        codes, scales = _pad_nvfp4_rows(codes, scales, pad_rows_to, prefix)
    # NVFP4_A16 trailing word is weight_scale_2 as a multiplier, bit-for-bit.
    return encode_nvfp4_a16(codes, scales, scale2.reshape(()), (n, k))


def _encode_nvfp4_w4a4_from_store(
    store: _SafetensorsStore, prefix: str, logical_shape: tuple[int, int]
) -> tuple[bytes, bytes]:
    n, k = logical_shape
    codes = store.get_u8(prefix + ".weight")
    scales = store.get_u8(prefix + ".weight_scale")
    scale2 = store.get(prefix + ".weight_scale_2")
    inp_scale = store.get(prefix + ".input_scale")
    if tuple(codes.shape) != (n, k // 2):
        raise ValueError(f"{prefix}.weight: expected {(n, k // 2)}, got {tuple(codes.shape)}")
    if tuple(scales.shape) != (n, k // 16):
        raise ValueError(f"{prefix}.weight_scale: expected {(n, k // 16)}, got {tuple(scales.shape)}")
    # Lumenfold NVFP4 W4A4 stores reciprocal divisors: 1 / weight_scale_2 and 1 / input_scale.
    w_div = _fp32_word_bytes(1.0 / _positive_scalar_f32(scale2, prefix + ".weight_scale_2"),
                             prefix + ".weight_scale_divisor")
    i_div = _fp32_word_bytes(1.0 / _positive_scalar_f32(inp_scale, prefix + ".input_scale"),
                             prefix + ".input_scale_divisor")
    return encode_nvfp4(codes, scales, w_div, (n, k)), i_div


def _encode_mxfp8_as_bf16(
    store: _SafetensorsStore, prefix: str, logical_shape: tuple[int, int]
) -> bytes:
    n, k = logical_shape
    codes = store.get_u8(prefix + ".weight")
    scales = store.get_u8(prefix + ".weight_scale_inv")
    if tuple(codes.shape) != (n, k):
        raise ValueError(f"{prefix}.weight: expected {(n, k)}, got {tuple(codes.shape)}")
    if tuple(scales.shape) != (n, k // 32):
        raise ValueError(f"{prefix}.weight_scale_inv: expected {(n, k // 32)}, got {tuple(scales.shape)}")
    if bool(((codes & 0x7F) == 0x7F).any()):
        raise ValueError(f"{prefix}.weight: non-finite E4M3FN code")
    if bool((scales == 0xFF).any()):
        raise ValueError(f"{prefix}.weight_scale_inv: NaN E8M0 scale (0xFF)")
    bf16 = dequantize_mxfp8_words(codes, scales, 32).to(torch.bfloat16)
    return encode_direct(bf16, "BF16")


def _encode_bf16(
    store: _SafetensorsStore, name: str, expected_shape: tuple[int, ...],
    *, fold_unit_offset: bool = False, pad_rows_to: int | None = None,
    patch_5d_to_2d: bool = False,
) -> bytes:
    t = store.get(name)
    if patch_5d_to_2d and t.ndim == 5:
        # Conv3d [out, C, T, H, W] -> Lumenfold gemma_processor [out, T, C, H, W] -> [out, T*C*H*W].
        t = t.permute(0, 2, 1, 3, 4).contiguous().reshape(t.shape[0], -1)
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"{name}: expected {expected_shape}, got {tuple(t.shape)}")
    if fold_unit_offset:
        t = (1.0 + t.to(torch.float32)).to(torch.bfloat16)
    elif t.dtype != torch.bfloat16:
        t = t.to(torch.bfloat16)
    if pad_rows_to is not None:
        t = _pad_bf16_rows(t, pad_rows_to, name)
    return encode_direct(t.contiguous(), "BF16")


def _build_text_geometry(cfg: dict) -> tuple[dict, list[str]]:
    if cfg.get("model_type") != "muse_glimmer":
        raise ValueError(f"expected model_type 'muse_glimmer', got {cfg.get('model_type')!r}")
    quant = cfg.get("quantization_config") or {}
    if quant.get("quant_method") != "modelopt" or quant.get("quant_algo") != "MIXED_PRECISION":
        raise ValueError(
            f"expected ModelOpt MIXED_PRECISION checkpoint, got {quant.get('quant_method')}/{quant.get('quant_algo')}"
        )
    tc = cfg["text_config"]
    if tc.get("tie_word_embeddings") is not False:
        raise ValueError("Muse-Glimmer-1.5 expects untied embed_tokens and lm_head")
    if tc.get("attention_bias"):
        raise ValueError("attention_bias is not supported")
    layers = int(tc["num_hidden_layers"])
    layer_types = list(tc["layer_types"])
    if len(layer_types) != layers or any(x not in ("sliding_attention", "full_attention") for x in layer_types):
        raise ValueError("invalid text_config.layer_types")
    thetas = [float(x) for x in tc["layer_rope_theta"]]
    if len(thetas) != layers:
        raise ValueError("invalid text_config.layer_rope_theta length")
    sliding_thetas = {t for kind, t in zip(layer_types, thetas) if kind == "sliding_attention"}
    full_thetas = {t for kind, t in zip(layer_types, thetas) if kind == "full_attention"}
    if len(sliding_thetas) != 1 or next(iter(sliding_thetas)) <= 0.0:
        raise ValueError(f"expected one positive sliding RoPE theta, got {sliding_thetas}")
    if full_thetas and full_thetas != {0.0}:
        raise ValueError(f"expected full-attention NoPE (theta=0), got {full_thetas}")
    head_dim = int(tc["head_dim"])
    vocab_size = int(tc["vocab_size"])
    qk_scale = float(tc.get("qk_scale_factor", 1.0))
    # Fold qk_scale_factor into attention_scale in FP32/FP64 (avoids BF16 rounding of 3.87 -> 3.875).
    g = dict(
        hidden=int(tc["hidden_size"]),
        residual=int(tc["hidden_size"]),
        residual_fp32=0,
        layers=layers,
        intermediate=int(tc["intermediate_size"]),
        output_rows=_pad128(vocab_size),
        token_domain=vocab_size,
        query_heads=int(tc["num_attention_heads"]),
        kv_heads=int(tc["num_key_value_heads"]),
        head_dim=head_dim,
        rotary_dim=0,
        sliding_rotary_dim=head_dim,
        rope_theta=0.0,
        sliding_rope_theta=next(iter(sliding_thetas)),
        rms_epsilon=float(tc["rms_norm_eps"]),
        post_norm_epsilon=float(tc.get("post_norm_eps", 1e-8)),
        attention_scale=qk_scale / math.sqrt(head_dim),
        embedding_scale=1.0,
        sliding_window=int(tc["sliding_window"]),
        max_context=int(tc["max_position_embeddings"]),
        logit_scale=float(tc["output_multiplier"]),
        logit_softcap=float(tc["final_logit_softcapping"]),
    )
    validate_resolved_geometry(g)
    return g, layer_types


def _build_vision_geometry(cfg: dict, proc_cfg: dict, text_g: dict) -> tuple[dict, dict]:
    vc = cfg["vision_config"]
    h = int(vc["hidden_size"])
    m = int(vc["intermediate_size"])
    heads = int(vc["num_attention_heads"])
    patch = int(vc["patch_size"])
    patch_temporal = int(vc.get("patch_temporal", 2))
    merge = int(vc["merge_size"])
    pos_embs = int(vc["max_position_embeddings"])
    if h % heads or h // heads not in (64, 72, 96) or merge != 2 or math.isqrt(pos_embs) ** 2 != pos_embs:
        raise ValueError("unsupported Muse-Glimmer-1.5 vision geometry")
    patch_dim = 3 * patch_temporal * patch * patch
    max_image_tokens = int(proc_cfg.get("max_image_tokens", 4096))
    max_video_frame_tokens = int(proc_cfg.get("max_video_frame_tokens", 256))
    vg = dict(
        muse_glimmer=1,
        layers=int(vc["num_hidden_layers"]),
        hidden=h,
        intermediate=m,
        heads=heads,
        patch_dim=patch_dim,
        merge=merge,
        position_embeddings=pos_embs,
        rotary_dim=h // heads,
        output_hidden=text_g["hidden"],
        rope_theta=float((vc.get("rope_parameters") or {}).get("rope_theta", 10000.0)),
        norm_epsilon=float(vc.get("layer_norm_eps", 1e-5)),
        projector_hidden=0,  # filled from vision_adapter.fc1 shape
        max_image_tokens=max_image_tokens,
    )
    processor = dict(
        muse_glimmer=True,
        gemma_version=0,
        image_token_id=int(cfg.get("image_token_id", 200092)),
        video_token_id=int(cfg.get("video_token_id", 200091)),
        patch_size=patch,
        temporal_patch_size=patch_temporal,
        spatial_merge_size=merge,
        position_embeddings=pos_embs,
        max_soft_tokens=max_image_tokens,
        max_image_tokens=max_image_tokens,
        max_video_frame_tokens=max_video_frame_tokens,
        fps=float(proc_cfg.get("fps", 2.0)),
        num_frames=int(proc_cfg.get("num_frames", 600)),
        use_ij_pos_encoding=bool(vc.get("use_ij_pos_encoding", True)),
        video_compression_ratio=int(vc.get("video_compression_ratio", 4)),
        image_mean=proc_cfg.get("image_mean", [0.5, 0.5, 0.5]),
        image_std=proc_cfg.get("image_std", [0.5, 0.5, 0.5]),
        resample=1,
        image_token="<|patch|>",
        video_token="<|video|>",
        boi_token="<|image_start|>",
        eoi_token="<|image_end|>",
        do_rescale=True,
        do_resize=True,
    )
    return vg, processor


def _build_dflash_geometry(dcfg: dict, text_g: dict) -> tuple[dict, list[int]]:
    if dcfg.get("architectures") != ["DFlash2DraftModel"]:
        raise ValueError(f"expected DFlash2DraftModel, got {dcfg.get('architectures')!r}")
    dc = dcfg["dflash_config"]
    targets = [int(i) for i in dc["target_layer_ids"]]  # 0-based, matching Meta config.json
    n = int(dcfg["num_hidden_layers"])
    layer_types = list(dcfg["layer_types"])
    local = sum(1 for x in layer_types if x == "sliding_attention")
    if local != n:
        raise ValueError(f"expected all {n} DFlash-2 layers to be sliding_attention, got {local}")
    h = int(dcfg["hidden_size"])
    dim = int(dcfg["head_dim"])
    rope = dcfg.get("rope_parameters") or {}
    dg = dict(
        hidden=h,
        layers=n,
        local_layers=local,
        intermediate=int(dcfg["intermediate_size"]),
        query_heads=int(dcfg["num_attention_heads"]),
        kv_heads=int(dcfg["num_key_value_heads"]),
        head_dim=dim,
        local_capacity=int(dcfg["sliding_window"]),
        mask_token=int(dc["mask_token_id"]),
        block_size=int(dc["block_size"]),
        max_context=int(dcfg["max_position_embeddings"]),
        rms_epsilon=float(dcfg["rms_norm_eps"]),
        rope_theta=float(rope.get("rope_theta", dcfg.get("rope_theta", 500000.0))),
        attention_scale=dim ** -0.5,
        feature_layers=len(targets),
        feature_rows=h * len(targets),
        conv_kernel=int(dc["conv_kernel_size"]),
        conv_group=int(dc["conv_group_size"]),
        selector_rank=int(dc["selector_rank"]),
        selector_top_k=int(dc["selector_top_k"]),
    )
    validate_dflash_geometry(dg, targets, text_g)
    return dg, targets


def _plan_and_stream(
    model_dir: Path,
    drafter_dir: Path | None,
    ablation_path: Path | None,
    ablation_strength: float | None,
    skip_vision: bool,
) -> tuple[dict, list[str], dict, dict | None, list[int] | None, list, dict[str, bytes], dict, list]:
    cfg = json.loads((model_dir / "config.json").read_text())
    proc_path = model_dir / "processor_config.json"
    raw_proc = json.loads(proc_path.read_text()) if proc_path.is_file() else {}
    proc_cfg = dict(raw_proc)
    for section in ("image_processor", "video_processor"):
        sub = raw_proc.get(section)
        if isinstance(sub, dict):
            proc_cfg.update(sub)
    g, layer_types = _build_text_geometry(cfg)
    h, q, kv, d, m = g["hidden"], g["query_heads"], g["kv_heads"], g["head_dim"], g["intermediate"]
    out_rows, tok_rows = g["output_rows"], g["token_domain"]
    q_rows, kv_rows = q * d, kv * d

    specs: list = []
    # Deferred producer list: (object_name, callable_returning_bytes) so peak RAM stays tiny.
    producers: list[tuple[str, object]] = []
    consumed_base: set[str] = set()

    def add_spec(name: str, shape: tuple[int, ...], fmt: str, layout: str, fn) -> None:
        specs.append(TensorSpec(name, shape, fmt, layout))
        producers.append((name, fn))

    def mark_nvfp4(prefix: str, w4a4: bool) -> None:
        consumed_base.update((prefix + ".weight", prefix + ".weight_scale", prefix + ".weight_scale_2"))
        if w4a4:
            consumed_base.add(prefix + ".input_scale")

    def mark_mxfp8(prefix: str) -> None:
        consumed_base.update((prefix + ".weight", prefix + ".weight_scale_inv"))

    def add_a16(obj_name: str, src_prefix: str, shape: tuple[int, int], store, pad_rows: int | None = None):
        target_shape = (pad_rows, shape[1]) if pad_rows is not None else shape
        add_spec(
            obj_name, target_shape, "NVFP4_A16", BLOCKSCALE_K16_M128X4_V1.name,
            lambda s=store, p=src_prefix, sh=shape, pr=pad_rows: _encode_nvfp4_a16_from_store(
                s, p, sh, pad_rows_to=pr
            ),
        )

    def add_w4a4(obj_name: str, src_prefix: str, shape: tuple[int, int], store, cache: dict):
        def produce_weight(s=store, p=src_prefix, sh=shape, c=cache, key=obj_name):
            w_bytes, i_bytes = _encode_nvfp4_w4a4_from_store(s, p, sh)
            c[key] = i_bytes
            return w_bytes

        def produce_divisor(c=cache, key=obj_name):
            return c.pop(key)

        add_spec(obj_name, shape, "NVFP4", BLOCKSCALE_K16_M128X4_V1.name, produce_weight)
        add_spec(obj_name + "/input_scale_divisor", (), "FP32", CONTIGUOUS_LE_V1.name, produce_divisor)

    base_store = _SafetensorsStore(model_dir)
    div_cache: dict[str, bytes] = {}
    qk_ones = encode_direct(torch.ones((d,), dtype=torch.bfloat16), "BF16")

    # Text embeddings & head (untied, zero-row padded 202048 -> 202112).
    mark_nvfp4(TEXT_PREFIX + "embed_tokens", False)
    add_a16("text/token_embedding", TEXT_PREFIX + "embed_tokens", (tok_rows, h), base_store, pad_rows=out_rows)
    mark_nvfp4("lm_head", False)
    add_a16("text/output_head", "lm_head", (tok_rows, h), base_store, pad_rows=out_rows)
    consumed_base.add(TEXT_PREFIX + "norm.weight")
    add_spec(
        "text/final_norm", (h,), "BF16", CONTIGUOUS_LE_V1.name,
        lambda: _encode_bf16(base_store, TEXT_PREFIX + "norm.weight", (h,), fold_unit_offset=False),
    )

    # 52 dense hybrid text layers.
    for i in range(g["layers"]):
        lp = f"{TEXT_PREFIX}layers.{i}."
        op = f"text/layers/{i}/"
        for dst_norm, src_norm in (
            ("input_norm", "input_layernorm.weight"),
            ("post_attention_norm", "post_attention_layernorm.weight"),
            ("pre_feedforward_norm", "pre_feedforward_layernorm.weight"),
            ("post_feedforward_norm", "post_feedforward_layernorm.weight"),
        ):
            consumed_base.add(lp + src_norm)
            add_spec(
                op + dst_norm, (h,), "BF16", CONTIGUOUS_LE_V1.name,
                lambda k=lp + src_norm: _encode_bf16(base_store, k, (h,), fold_unit_offset=True),
            )
        # Parameter-free QK RMSNorm -> BF16 ones; qk_scale_factor folded into geometry.attention_scale.
        add_spec(op + "attention/query_norm", (d,), "BF16", CONTIGUOUS_LE_V1.name, lambda b=qk_ones: b)
        add_spec(op + "attention/key_norm", (d,), "BF16", CONTIGUOUS_LE_V1.name, lambda b=qk_ones: b)
        for dst_role, src_role, sh in (
            ("attention/query", "self_attn.q_proj", (q_rows, h)),
            ("attention/key", "self_attn.k_proj", (kv_rows, h)),
            ("attention/value", "self_attn.v_proj", (kv_rows, h)),
            ("attention/gate", "self_attn.gate_proj", (q_rows, h)),
            ("attention/output", "self_attn.o_proj", (h, q_rows)),
        ):
            mark_nvfp4(lp + src_role, False)
            add_a16(op + dst_role, lp + src_role, sh, base_store)
        for dst_role, src_role, sh in (
            ("mlp/gate", "mlp.gate_proj", (m, h)),
            ("mlp/up", "mlp.up_proj", (m, h)),
            ("mlp/down", "mlp.down_proj", (h, m)),
        ):
            mark_nvfp4(lp + src_role, True)
            add_w4a4(op + dst_role, lp + src_role, sh, base_store, div_cache)

    # Vision tower (50 layers: MXFP8 -> exact BF16, fc1 -> NVFP4_A16, rest BF16).
    vg: dict = {}
    processor: dict | None = None
    if not skip_vision and "vision_config" in cfg and base_store.has(VISION_PREFIX + "patch_embedder.patch_embedding.weight"):
        vg, processor = _build_vision_geometry(cfg, proc_cfg, g)
        vh, vm = vg["hidden"], vg["intermediate"]
        merge_h = vh * vg["merge"] * vg["merge"]
        fc1_shape = base_store.headers["model.vision_adapter.fc1.weight"][0]
        ph = int(fc1_shape[0])
        if int(fc1_shape[1]) != merge_h:
            raise ValueError(f"vision_adapter.fc1 shape {fc1_shape} disagrees with merged hidden {merge_h}")
        vg["projector_hidden"] = ph

        k_patch = VISION_PREFIX + "patch_embedder.patch_embedding.weight"
        k_pos = VISION_PREFIX + "patch_embedder.position_embedding_table.weight"
        consumed_base.update((k_patch, k_pos))
        add_spec(
            "vision/patch_embedding", (vh, vg["patch_dim"]), "BF16", CONTIGUOUS_LE_V1.name,
            lambda k=k_patch, sh=(vh, vg["patch_dim"]): _encode_bf16(base_store, k, sh, patch_5d_to_2d=True),
        )
        add_spec(
            "vision/position_embedding", (vg["position_embeddings"], vh), "BF16", CONTIGUOUS_LE_V1.name,
            lambda k=k_pos, sh=(vg["position_embeddings"], vh): _encode_bf16(base_store, k, sh),
        )
        for dst_norm, src_norm in (("pre_norm", "ln_pre"), ("post_norm", "ln_post")):
            for part in ("weight", "bias"):
                k = f"{VISION_PREFIX}{src_norm}.{part}"
                consumed_base.add(k)
                add_spec(
                    f"vision/{dst_norm}/{part}", (vh,), "BF16", CONTIGUOUS_LE_V1.name,
                    lambda k=k: _encode_bf16(base_store, k, (vh,)),
                )
        for idx, (src_name, sh) in enumerate((
            ("model.vision_adapter.fc1.weight", (ph, merge_h)),
            ("model.vision_adapter.fc2.weight", (ph, ph)),
            ("model.vision_projection.weight", (h, ph)),
        )):
            consumed_base.add(src_name)
            add_spec(
                f"vision/projector/{idx}", sh, "BF16", CONTIGUOUS_LE_V1.name,
                lambda k=src_name, sh=sh: _encode_bf16(base_store, k, sh),
            )
        for i in range(vg["layers"]):
            vp = f"{VISION_PREFIX}layers.{i}."
            op = f"vision/layers/{i}/"
            for dst_role, src_role, sh in (
                ("attention/query", "attn.q_proj", (vh, vh)),
                ("attention/key", "attn.k_proj", (vh, vh)),
                ("attention/value", "attn.v_proj", (vh, vh)),
                ("attention/output", "attn.proj", (vh, vh)),
                ("mlp/fc2", "mlp.fc2", (vh, vm)),
            ):
                mark_mxfp8(vp + src_role)
                add_spec(
                    op + dst_role, sh, "BF16", CONTIGUOUS_LE_V1.name,
                    lambda p=vp + src_role, sh=sh: _encode_mxfp8_as_bf16(base_store, p, sh),
                )
                bk = f"{vp}{src_role}.bias"
                consumed_base.add(bk)
                add_spec(
                    op + dst_role + "_bias", (sh[0],), "BF16", CONTIGUOUS_LE_V1.name,
                    lambda k=bk, n=sh[0]: _encode_bf16(base_store, k, (n,)),
                )
            # vision mlp.fc1 is W4A16_NVFP4 -> preserve bit-for-bit as NVFP4_A16.
            mark_nvfp4(vp + "mlp.fc1", False)
            add_a16(op + "mlp/fc1", vp + "mlp.fc1", (vm, vh), base_store)
            fc1_b = vp + "mlp.fc1.bias"
            consumed_base.add(fc1_b)
            add_spec(
                op + "mlp/fc1_bias", (vm,), "BF16", CONTIGUOUS_LE_V1.name,
                lambda k=fc1_b: _encode_bf16(base_store, k, (vm,)),
            )
            for norm in ("norm1", "norm2"):
                for part in ("weight", "bias"):
                    k = f"{vp}{norm}.{part}"
                    consumed_base.add(k)
                    add_spec(
                        f"{op}{norm}/{part}", (vh,), "BF16", CONTIGUOUS_LE_V1.name,
                        lambda k=k: _encode_bf16(base_store, k, (vh,)),
                    )
    elif skip_vision:
        consumed_base.update(k for k in base_store.headers if k.startswith(("model.vision_",)))

    extra_base = set(base_store.headers) - consumed_base
    if extra_base:
        base_store.close()
        raise ValueError(f"unconsumed base checkpoint tensors ({len(extra_base)}): {sorted(extra_base)[:12]}")

    # DFlash-2 drafter (unfused attention/{query,key,value} + mlp/{gate,up} for MarlinTiles!).
    dg: dict | None = None
    targets: list[int] | None = None
    draft_store: _SafetensorsStore | None = None
    if drafter_dir is not None:
        draft_store = _SafetensorsStore(drafter_dir)
        dcfg = json.loads((drafter_dir / "config.json").read_text())
        dg, targets = _build_dflash_geometry(dcfg, g)
        dh, dm, dd = dg["hidden"], dg["intermediate"], dg["head_dim"]
        dq, dkv = dg["query_heads"] * dd, dg["kv_heads"] * dd
        conv_k = dg["conv_kernel"]
        conv_rows = (dh // dg["conv_group"]) * 2 * conv_k
        rank = dg["selector_rank"]
        consumed_draft: set[str] = set()

        def mark_d_nvfp4(prefix: str) -> None:
            consumed_draft.update((prefix + ".weight", prefix + ".weight_scale", prefix + ".weight_scale_2"))

        mark_d_nvfp4("fc")
        add_a16("dflash/feature_projection", "fc", (dh, dg["feature_rows"]), draft_store)
        consumed_draft.update(("hidden_norm.weight", "norm.weight"))
        add_spec("dflash/context_norm", (dh,), "BF16", CONTIGUOUS_LE_V1.name,
                 lambda: _encode_bf16(draft_store, "hidden_norm.weight", (dh,)))
        add_spec("dflash/final_norm", (dh,), "BF16", CONTIGUOUS_LE_V1.name,
                 lambda: _encode_bf16(draft_store, "norm.weight", (dh,)))
        for i in range(dg["layers"]):
            lp = f"layers.{i}."
            op = f"dflash/layers/{i}/"
            consumed_draft.add(lp + "input_layernorm.weight")
            add_spec(op + "input_norm", (dh,), "BF16", CONTIGUOUS_LE_V1.name,
                     lambda k=lp + "input_layernorm.weight": _encode_bf16(draft_store, k, (dh,)))
            consumed_draft.add(lp + "self_attn.q_norm.weight")
            add_spec(op + "attention/query_norm", (dd,), "BF16", CONTIGUOUS_LE_V1.name,
                     lambda k=lp + "self_attn.q_norm.weight": _encode_bf16(draft_store, k, (dd,)))
            consumed_draft.add(lp + "self_attn.k_norm.weight")
            add_spec(op + "attention/key_norm", (dd,), "BF16", CONTIGUOUS_LE_V1.name,
                     lambda k=lp + "self_attn.k_norm.weight": _encode_bf16(draft_store, k, (dd,)))
            for dst_role, src_role, sh in (
                ("attention/query", "self_attn.q_proj", (dq, dh)),
                ("attention/key", "self_attn.k_proj", (dkv, dh)),
                ("attention/value", "self_attn.v_proj", (dkv, dh)),
                ("attention/output", "self_attn.o_proj", (dh, dq)),
            ):
                mark_d_nvfp4(lp + src_role)
                add_a16(op + dst_role, lp + src_role, sh, draft_store)
            consumed_draft.add(lp + "post_attention_layernorm.weight")
            add_spec(op + "post_attention_norm", (dh,), "BF16", CONTIGUOUS_LE_V1.name,
                     lambda k=lp + "post_attention_layernorm.weight": _encode_bf16(draft_store, k, (dh,)))
            for dst_role, src_role, sh in (
                ("mlp/gate", "mlp.gate_proj", (dm, dh)),
                ("mlp/up", "mlp.up_proj", (dm, dh)),
                ("mlp/down", "mlp.down_proj", (dh, dm)),
            ):
                mark_d_nvfp4(lp + src_role)
                add_a16(op + dst_role, lp + src_role, sh, draft_store)
            for branch in ("attention_conv", "mlp_conv"):
                bk = f"{lp}{branch}.base_kernel"
                pk = f"{lp}{branch}.kernel_projection.weight"
                consumed_draft.update((bk, pk))
                add_spec(f"{op}{branch}/base_kernel", (2, conv_k, dh), "BF16", CONTIGUOUS_LE_V1.name,
                         lambda k=bk: _encode_bf16(draft_store, k, (2, conv_k, dh)))
                add_spec(f"{op}{branch}/kernel_projection", (conv_rows, dh), "BF16", CONTIGUOUS_LE_V1.name,
                         lambda k=pk: _encode_bf16(draft_store, k, (conv_rows, dh)))
        hp = "candidate_selector.hidden_projection.weight"
        consumed_draft.add(hp)
        add_spec("dflash/selector/hidden_projection", (rank, dh), "BF16", CONTIGUOUS_LE_V1.name,
                 lambda k=hp: _encode_bf16(draft_store, k, (rank, dh)))
        for role in ("predecessor_codebook", "successor_codebook"):
            ck = f"candidate_selector.{role}"
            consumed_draft.add(ck)
            add_spec(
                f"dflash/selector/{role}", (out_rows, rank), "BF16", CONTIGUOUS_LE_V1.name,
                lambda k=ck: _encode_bf16(draft_store, k, (tok_rows, rank), pad_rows_to=out_rows),
            )
        extra_draft = set(draft_store.headers) - consumed_draft
        if extra_draft:
            draft_store.close()
            base_store.close()
            raise ValueError(f"unconsumed DFlash-2 tensors ({len(extra_draft)}): {sorted(extra_draft)[:12]}")

    # Optional OpenUncensored FP32 directional ablation vectors (104 vectors + strengths).
    ablation_handle = None
    if ablation_path is not None:
        if ablation_strength is not None and (not math.isfinite(ablation_strength) or ablation_strength < 0.0):
            raise ValueError(f"--ablation-strength must be finite and >= 0, got {ablation_strength}")
        ablation_handle = safe_open(str(ablation_path), framework="pt", device="cpu")
        akeys = set(ablation_handle.keys())
        for i in range(g["layers"]):
            for dst_kind, src_kind in (("attention", "attn"), ("mlp", "mlp")):
                vk = f"V.layers.{i}.{src_kind}.V"
                sk = f"V.layers.{i}.{src_kind}.s"
                if vk not in akeys or sk not in akeys:
                    raise ValueError(f"{ablation_path}: missing {vk} or {sk}")

                def produce_vec(fh=ablation_handle, k=vk, width=h):
                    v = fh.get_tensor(k).to(torch.float32).reshape(-1)
                    if v.numel() != width:
                        raise ValueError(f"{k}: expected {width} elements, got {v.numel()}")
                    if not bool(torch.isfinite(v).all()):
                        raise ValueError(f"{k}: non-finite values in ablation vector")
                    norm = float(torch.linalg.vector_norm(v))
                    if not (0.999 <= norm <= 1.001):
                        raise ValueError(f"{k}: expected unit-norm vector, got norm={norm}")
                    return encode_direct((v / norm).contiguous(), "FP32")

                def produce_str(fh=ablation_handle, k=sk, override=ablation_strength):
                    s = float(override) if override is not None else float(fh.get_tensor(k).to(torch.float32).reshape(()))
                    if not math.isfinite(s) or s < 0.0:
                        raise ValueError(f"{k}: invalid ablation strength {s}")
                    return encode_direct(torch.tensor(s, dtype=torch.float32), "FP32")

                add_spec(f"ablation/layers/{i}/{dst_kind}/vector", (h,), "FP32", CONTIGUOUS_LE_V1.name, produce_vec)
                add_spec(f"ablation/layers/{i}/{dst_kind}/strength", (), "FP32", CONTIGUOUS_LE_V1.name, produce_str)

    # Frontend resources.
    resources: dict[str, bytes] = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        resources["frontend/" + name] = (model_dir / name).read_bytes()
    tok_cfg = json.loads(resources["frontend/tokenizer_config.json"])
    tok_cfg["response_template"] = {"type": "muse_glimmer"}
    resources["frontend/tokenizer_config.json"] = json.dumps(tok_cfg).encode()
    if processor is not None:
        resources["frontend/preprocessor_config.json"] = json.dumps(processor).encode()
    for name, data in resources.items():
        specs.append(ResourceSpec(name, "raw-bytes-v1", len(data)))

    stores = {"base": base_store, "draft": draft_store, "ablation": ablation_handle}
    return g, layer_types, vg, dg, targets, specs, resources, stores, producers


def convert_safetensors(
    model_dir: str | Path,
    output: str | Path,
    *,
    drafter_dir: str | Path | None = None,
    ablation_path: str | Path | None = None,
    ablation_strength: float | None = None,
    skip_vision: bool = False,
) -> Path:
    model_path = Path(model_dir).resolve()
    draft_path = Path(drafter_dir).resolve() if drafter_dir else None
    abl_path = Path(ablation_path).resolve() if ablation_path else None
    out_path = Path(output).resolve()

    g, layer_types, vg, dg, targets, specs, resources, stores, producers = _plan_and_stream(
        model_path, draft_path, abl_path, ablation_strength, skip_vision
    )
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".partial")
        with ArtifactWriter(
            tmp_path,
            ArtifactIdentity("muse-glimmer", "nvfp4-mixed", "muse_glimmer"),
            specs,
            geometry=g,
            layer_types=layer_types,
            vision_geometry=vg or None,
            dflash_geometry=dg,
            dflash_target_layers=targets,
        ) as writer:
            for name, fn in producers:
                writer.write(name, fn())
            for name, data in resources.items():
                writer.write(name, data)
        tmp_path.replace(out_path)
        meta = {
            "source": str(model_path),
            "drafter": str(draft_path) if draft_path else None,
            "ablation": str(abl_path) if abl_path else None,
            "ablation_strength_override": ablation_strength,
            "vision": bool(vg),
            "weights_id": "nvfp4-mixed",
            "bytes": out_path.stat().st_size,
        }
        Path(str(out_path) + ".conversion.json").write_text(json.dumps(meta, indent=2))
        return out_path
    finally:
        stores["base"].close()
        if stores["draft"] is not None:
            stores["draft"].close()
