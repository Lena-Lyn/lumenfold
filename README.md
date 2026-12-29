# Lumenfold

**Zero-Python C++20 / CUDA 20 universal elastic local inference engine — turning consumer and workstation GPUs (`sm_120a` Blackwell, `sm_90a` Hopper, `sm_89` Ada) into extreme-performance local compute workers for cloud SOTA orchestrators.**

English | [简体中文](README.zh-CN.md) · **Verified Build:** `perf/dignity-v8` (`2026-12-27`, full 15-target ODR-safe rebuild on top of `0b16c18`/`3e38b82`, preserving `v7` `dd490e39` / `22c2a3e` and `v5` `43f08f09` dated baselines)

- **Deep-dive docs:** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

![Cloud SOTA Orchestrator to Elastic Local GPU Worker](docs/assets/distributed-worker-pool.svg)

---

## 1. Why Lumenfold

Conventional local inference stacks force an artificial choice: optimize for one low-latency chat window while DDR5 and NVMe sit idle, or pre-slice VRAM into fixed concurrency slots that slash context ceilings and force restarts whenever traffic shifts between solo deep reasoning and multi-agent bursts.

Lumenfold unifies GPU VRAM, `MemAvailable`-clamped pinned host DDR5, and cross-restart persistent `O_DIRECT` NVMe into **one zero-floor elastic compute worker** steered by cloud SOTA orchestrators (or interactive clients) over a physically isolated HTTP control plane:

1. **Zero-Preset Elastic CUDA VMM (`--max-num-seqs auto`, `floor_slots = 0`)**: Exposes **`128` virtual lanes** via CUDA Driver VMM (`cuMemMap`/`cuMemUnmap`) with zero idle per-slot VRAM lock-in (`mapped_slot_vram_bytes = 0` at boot idle and post-run idle). Combined with lazy zero-floor `GpuPrefixStorage` and dynamic `PrefillGraphFamily` growth gated on real free VRAM (`0b16c18`/`3e38b82`), one process scales seamlessly from solo `1M` deep reasoning to **`C=64`** heterogeneous bursts — **zero restarts, zero preemptions**.
2. **Native `1M` Pure-VRAM Context (`--max-model-len auto`, `YaRN = OFF`)**: Clamps logical context to native **`1,048,576` tokens** (`yarn_enabled = false`, `rope_scaling_factor = 1.0`) over 64-token paged `NVFP4`/`FP8`/`INT8`/`BF16` KV pools — no per-lane context slicing, no silent RoPE distortion, full thinking always ON (`--thinking-retention all`), zero output truncation.
3. **Solo Bandwidth-Roofline Speed + Resident MXFP8 Vision + `C=64` Throughput**: On `perf/dignity-v8` (`2026-12-27`, Wave 4), **Muse-Glimmer-1.5** reaches **`343.9 tok/s`** `_MEAN` (`+6.2%` vs Wave 3 `323.9`), **`266.8 tok/s`** `chat_en` / **`236.9 tok/s`** `chat_zh` (`T=1.0, top_p=0.95, top_k=64`, full thinking ON), **`555.9 tok/s`** `struct_t0` (`563.7` on `struct_t0_512`), **`315.9 tok/s`** `cu_img`, **`1,244.2 tok/s`** shared-prefix `B=8` (`sum_dec=1,814.6`), **`2.22–2.54×`** faster `53K–101K` short-follow-up TTFT (`capy-flash` Split-KV), and **`36.5×`** faster cold `1280×720` vision TTFT (`11,128 → 305 ms`; fresh `212.7 ms`, warm `110 ms`) with resident MXFP8 ViT (`2,064,384` KV tokens, `6.48 GB` free). **Qwen4-35B-A3B** hits **`432.5 tok/s`** `conv_t0`, **`425.3 tok/s`** `prose_t1`, **`414.6 tok/s`** `zh_t1`, **`688.0 tok/s`** `struct_t0`, **`1,123.5 tok/s`** shared-prefix `B=8` (`sum_dec=1,503.0`), and **`121.0 ms`** fresh `1280×720` vision TTFT (`-43.5%`).
4. **3-Tier Prefix Cache with Cross-Midnight & Cross-Restart Persistence (`VRAM / Host DDR5 / O_DIRECT NVMe`)**: Active kernels read L1 VRAM only (64-token Radix tree, 2-hit promotion, SHA-256 chain keys). Named `session_id` states in VRAM are **never implicitly evicted**; host cache auto-clamps to live `MemAvailable` (`8.60 GiB` on a 35 GiB WSL2 VM); L3 `O_DIRECT` NVMe (`FileKvStore`, `SGK2`, dual `xxHash64`) now writes **`prefix_index.v1.bin`** so cold restarts re-hydrate indexed prefixes automatically (**`29` prefixes / `4.14 GiB`** on Glimmer, **`14` / `1.37 GiB`** on Qwen4, `0 skipped`). Implicit `strftime_now()` wall-clock date injection is **OFF by default (Option A)** so crossing midnight `00:00` never invalidates cached prompts.
5. **Physical-Isolation Bitter-Lesson Control Plane (`--control-port 5095`)**: Serves **11 `/v1/control/*` routes + `/health`** on a dedicated HTTP socket + 16-thread pool (**`p95 = 0.55 ms`** under peak chaos load in `v5` `43f08f09`). The engine owns exact physical telemetry (27 fields) and deterministic mechanisms (`/priority`, `/requests` cancel, `/park`, `/thaw`, `/qos` VIP isolation); external orchestrators own 100% of policy.
6. **Universal Multi-Family, Multi-Protocol Binary**: Single zero-Python engine (`lumenfold-engine` + `liblumenfold.so`, plus `lumenfold-cli` and `lumenfold-embed`) compiling **15 generative model families** + **2 embedding models**, serving **OpenAI** (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/tokenize`), **Anthropic** (`/v1/messages`, `/v1/messages/count_tokens`), **Embeddings** (`/v1/embeddings`), **Resident MXFP8 Vision** (`--vision-fp8` default on both flagships; optional `--offload-vision`), `VisionOutputCache`, singleflight, 7 tool-call parsers, thinking retention, and fused FP32 directional ablation (when bundled in the checkpoint). Per-model flags are resolved from `.lumenfold` headers via `resolve-model.py --probe` + `launch-engine` (maintained in the companion Station deployment repo) — zero hardcoded model names in the engine.

![Lumenfold Universal Architecture](docs/assets/architecture.svg)

---

## 2. Universal Model Matrix (15 Generative Families + 2 Embedding Models)

All **15** `serve_t_*` families compile into one `lumenfold-engine` binary (`csrc/src/serve/targets/registry.cpp`) for both single-GPU and multi-GPU pipeline-parallel serving.

![All 15 Compiled Model Families](docs/assets/model-matrix.svg)

| # | Target Key | Representative Models | Structure | Vision | Speculative | Weight Profiles |
|---:|---|---|---|---|---|---|
| 1 | `muse_glimmer` | `Muse-Glimmer-1.5-30B` *(Flagship)* | 52L dense (39 SWA `2K` + 13 global), `1M` ctx, 104 FP32 ablation vecs | Yes (`--vision-fp8`, MXFP8 ViT resident) | DFlash-2 (`5L`, `k<=15`) | `nvfp4-mixed`, `groupwise-int` |
| 2 | `qwen4exp` | `Qwen4-35B-A3B` *(Flagship)* | 40L MoE (30 GDN + 10 QSA), 256E top-8 + shared, 4-stream HC, PLE | Yes (`--vision-fp8`, MXFP8 ViT resident) | DFlash-2 (`5L`, `k<=7`) / MTP (`1L`) | `routed-nvfp4-hc-v1`, `w8-hc-v1` |
| 3 | `qwen3` | `Qwen3`, `Qwen3-VL` | Dense full-attn GQA (28L def., 40K) | Yes (`qwen3_vl`) | — | `groupwise-int` |
| 4 | `qwen3_moe` | `Qwen3-30B-A3B`, `235B-A22B` | MoE full-attn GQA (48L def., 128E top-8) | Yes (`qwen3_vl_moe`) | — | `groupwise-int` |
| 5 | `qwen3_5` | `Qwen3.5` (0.8–4B), `3.6/3.8-27B` | Dense 3:1 GDN + full-attn (262K) | Yes (24L ViT) | DFlash / MTP | `bf16`, `fp8-*`, `nvfp4-*`, `groupwise-int` |
| 6 | `qwen3_5_moe` | `Qwen3.5-35B-A3B`, `122B-A10B` | MoE 3:1 GDN + full (40L, 256E top-8) | Yes | DFlash / MTP | `routed-nvfp4`, `fp8-block`, `modelopt`, `groupwise-int` |
| 7 | `gemma3` | `Gemma 3` (`270M`–`27B`), `gemma_vl` | Dense SWA `512` + global, 4 norms, FP32 ablation | Yes | — | `groupwise-int` |
| 8 | `gemma4` | `Gemma 4` (`12B` / `31B-it`) | Dense 5:1 SWA `1K` + global, dual head dim (262K) | Yes | — | `groupwise-int` |
| 9 | `gemma4_e` | `Gemma 4` (`E2B` / `E4B-it`) | Dense SWA `512` + global + PLE + KV sharing (262K) | Yes | — | `groupwise-int` |
| 10 | `gemma4_moe` | `Gemma 4` (`26B-A4B`) | MoE 30L SWA `1K` + global, 128E GELU top-8 + dense FFN | Yes (`280\|560\|1120`) | DFlash (`k<=15`) | `routed-nvfp4`, `groupwise-int` |
| 11 | `llama` | Llama family (`TinyLlama`, Llama 3/4) | Dense full-attn GQA | — | — | `groupwise-int` |
| 12 | `lfm2` | `LFM2`, `LFM2-MoE`, `LFM2-VL` | 10 short-conv (`k=3`) + 6 full, 32/64E top-4 (128K) | Yes (`lfm2_vl`) | — | `groupwise-int` |
| 13 | `glm5_next` | `GLM-5.3-Flash` | 45L MoE (34 KDA + 11 absorbed MLA NoPE), 288E, `1M` | — | MTP (`k<=5`) | `w8-mhc-v1` |
| 14 | `spark2_5` | `Spark-X2.5` | Dense SWA + global attn-only, FP32 residual | — | — | `groupwise-int` |
| 15 | `inkling2` | `Inkling-2-Mini` | Looped MoE (24→48 visits, 128E top-8), AttnRes, `1M` (`sm_120`) | Yes (Pillow-exact) | DSpark (`k<=7`) | `release+attn-bf16*` (BF16/FP8) |

- **Embeddings (`lumenfold-embed`)**: Serves `gemma_embedding` & `harrier` on `/v1/embeddings` (GPU or CPU `OpenMP`/`AVX-512`/`ZenDNN`/`oneDNN`).
- **Scope note**: `mistral5` (e.g., `NemoChonk-Nano-95B-A7B`) is **not** implemented in Lumenfold (no DeltaProduct / SDSA / Tekken target yet; only generic `GgmlType::MXFP4` block decoding exists).
- **Quantization & Frontend**: `NVFP4`, `NVFP4_A16`, `MXFP4`, `MXFP8`, `FP8` (row/channel/128×128 block), `W8G32`, `Q4/Q5/Q6`, direct GGUF K/I-quants (`Q2_K`..`Q8_0`, `IQ1_S`..`IQ4_NL`); 7 tool parsers (`muse_glimmer`, `qwen3_coder`/`qwen3_xml`, `hermes`, `spark25`, `llama3_json`/`llama4_json`, `gemma4`), reasoning parsers (`qwen3`, `deepseek_r1`, `glm4_moe`, `think`), `llguidance`/`xgrammar` grammars, server-side SHA-256 thinking retention (`512 MiB` LRU / 6h TTL), LoRA hot-swap, `/sleep` & `/wake_up`.

---

## 3. Blackwell `sm_120a` Engineering Upgrades (`perf/dignity-v8` · `2026-12-27`)

Requires **CUDA `>= 13.0`** (185 W8/NVFP4 kernels declare 49–97 KiB static shared memory). Building on `v5`/`v7` foundations (`W16` 1× KV scan, register-halved `nvfp4_window_gemm` `96–124 regs` `0` spills, fused `reduce_ks + directional_ablate` Cluster DSMEM, `argmax` PDL zeroing, `UniformPages`, `SuffixAutomaton`, `CHECKPOINT_MAX_CONCURRENCY=16`), `perf/dignity-v8` ships ten major upgrades (Waves 1–4) across a **full 15-target ODR-safe rebuild**:

- **Resident MXFP8 Muse-Glimmer Vision + `MuseGridCache` + SM120 FP8 `D=96` Attention** (`muse_vision_fp8.h`, `vision_fp8.cpp`, `muse_vision.cpp`, `vision_attention_fp8.{cuh,cu}`): Keeps Muse-Glimmer's ViT resident in VRAM (`1,208.9 MiB`) with MXFP8 projections across 50L `q/k/v/o/fc2` + 3 projector linears (`fc1` stays native `NVFP4_A16`), caches grid metadata across calls (`MuseGridCache`), and routes `>= 6144`-patch frames to SM120 FP8 `D=96` ViT attention (`LUMENFOLD_MUSE_VISION_FP8_ATTN_MIN_PATCHES=6144`) — cutting `1280×720` cold TTFT **`11,128 → 305 ms` (`36.5×`)** and steady fresh **`6,796 → 213 ms`** (pure ViT `103 ms` = `~65×`, warm `110 ms`) with byte-identical `T=0.0` bbox grounding.
- **`VisionTowerGridCache` for Qwen4 ViT** (`vision_tower.cpp`): Eliminates 28 redundant H2D `position_ids` / `cu_seqlens` copies per image (29→1), dropping Qwen4 `1280×720` fresh TTFT **`214.3 → 121.0 ms` (`-43.5%`)**, cold **`445 → 163 ms`**, steady **`99–101 ms`**, and warm **`12 ms`**.
- **Fused DFlash-2 Conv-RMSNorm + Ablation Alignment** (`dflash2.{cuh,cu,h}`, `dflash_impl.h`): Templated `dflash_conv_rmsnorm_kernel<DoAblate>` fuses RMSNorm + causal conv + optional FP32 ablation alignment (`LUMENFOLD_DFLASH_ABLATION_ALIGN=1` on Muse-Glimmer; `<false>` zero-overhead path on Qwen4, which has no bundled ablation vectors).
- **`SoloRoutePolicy` 7-Arm `M=16` Default & Non-Tree Timing Fix** (`adaptive_dflash.h`): Promotes `M=16` as the default anchor with **`4.2 / 4.8` tpr** hysteresis promotion to `M=24 / M=32` (eliminating `M=24/32` thrash on Muse-Glimmer), and removes unconditional per-round event timing overhead on non-tree (`SoloCond`) decode paths so Qwen4 avoids redundant `cudaEvent` round-trips.
- **Persistent `While` Doorbell Stability (`+1` Lookahead KV Page + Warmup Capture)** (`program_impl.h`, `generation_service.cpp`): Retains one lookahead 64-token KV page during active DFlash decode — eliminating `disarm(trim_kv)` boundary stalls (**`0` across `818` rounds**) — and pre-captures the sampled speculative `While` doorbell inside `warmup()`.
- **Basalt `714ed48fb6` SM120 Routed W4A16 `L2::evict_first`** (`tma_w4a16_moe.{cuh,_body.inc}`): Ports `createpolicy.fractional.L2::evict_first.b64` + `cp.async.cg.shared.global.L2::cache_hint` onto routed W4A16 expert weight loads so streaming Qwen4 experts do not thrash active KV/activation cache lines in the 96 MiB L2.
- **`capy-flash v0.21.0` Short-Message-in-Long-Context Split-KV Routing** (`ops/wrapper/gqa_attention.cpp`, `LUMENFOLD_GQA_NVFP4_LONG_SPLIT_MAX_WIDTH=320`): Routes `width=33..320` Muse-Glimmer `NVFP4` global layers at `>=32K` cached context to Split-KV tiles instead of under-utilized Flash-NVFP4 (`32–128` CTAs on 170 SMs) — warm `T=0.0` parity `match=True`, **`2.43–2.53×`** faster at `53K` and **`1.42–2.54×`** faster at `101K`.
- **Basalt `dab75a331d` CUDA Stream Priorities** (`core/device.cu`, `dflash_impl.h`, `sparse_moe.cpp`, `qwen4exp/variant.cpp`, `host_tier_impl.h`): High priority on compute/DFlash/MoE streams and low priority on `load_stream` / `copy_stream` — eliminating ITL spikes from background KV/load transfers.
- **Wave 6 SM80+/SM120 `redux.sync` Top-K MoE Routing & CUDA 13.5 Upgrade** (`91e1f43`, `sparse_moe_route.cuh`, `tma_w4a16_moe.{cuh,_body.inc}`, `LUMENFOLD_MOE_FAST_TOPK=0` disables): Ports Basalt `4e57c772e` hardware `__reduce_max_sync`/`__reduce_min_sync` alive-bitmask top-k routing onto Qwen4 W4A16 MoE (default ON) and upgrades WSL runtime/compiler to **CUDA 13.5** (`nvcc`/`ptxas V13.5.79`, `libcublasLt.so.13.11.0.59`, `libcudart.so.13.5.76`), with hot-path `sinfer_ops` CUDA objects rebuilt. Qwen4 solo `ms/r` dropped **`-5.6%` to `-8.8%`** vs `Q_base` (`prose 5.21→4.92`, `zh 5.14→4.69`, `conv 5.17→4.79`, `struct 5.82→5.45`), `B=8` rose **`954.0→1,095.5` (`+14.8%`)**; Glimmer `B=4/B=8` `sum_dec` jumped to **`1,293.3` (`+20.5%`) / `2,167.3 tok/s` (`+19.6%`)**, `agent_t1` `211.4→198.4 ms`, `4K` prefill `415→391 ms` (`16,046 tok/s`) with exact `T=0.0` SHA-256 parity and zero extra VRAM (`kv_cap=2,064,384` / `1,179,648`). *(Evaluated & rejected in Wave 6: `MOE_ROUTER_PLAN_FUSED` crashed `cudaErrorIllegalAddress`; `PROMPT_ATTENTION_FP8_D128_W12` regressed 5/6 Glimmer prefill sizes incl. `65K +163.5 ms`; `VISION_ATTN_PIPELINED` regressed 1080p and drifted `seed=11` bbox; `SAMPLING_SORT64` regressed Glimmer `B=8` `sum_dec` twice [`1858.5→1776.3`, `1875.5→1799.6`]; `GDN_MID_CHAIN_PIPELINED` was flat/slower on Qwen4 solo. External Windows `D:\Basalt` `NemoChonk-Nano-95B` reference upgraded to `4e57c772e` + CUDA 13.5 `k=3` [`4f61b662f`].)*
- **Wave 5 Single-Pass Coalesced SM120 NVFP4 Activation Quantizer** (`4ff2c97`, `ops/linear/nvfp4/nvfp4_w4a4{,_mma.cuh}`, `LUMENFOLD_GLIMMER_FUSED_FP4_PREFILL=0` disables): Replaces per-group loads/17-div quantize with a zero-smem, zero-barrier warp-shuffle 1-pass kernel (`27–29 regs`, `0 spills`, 16 B `uint4` loads, 1 `__fdiv_rn`/16 elems, packed 4-byte scale stores) for `T>16`, speeding up **`6/6`** cold prefill sizes (**`-2.3%` to `-9.3%`**: `512: 70.0→66.5 ms`, `4K: 399.5→397.0 ms`, `16K: 1,859→1,814 ms`, `32K: 4,033.5→3,923 ms`, `64K: 9,420→9,142.5 ms` / `-277.5 ms`) with `12/12` needle accuracy, exact `T=0.0` SHA-256 parity, and zero extra VRAM. *(Evaluated & rejected in Wave 5: fused prefill `ablate+norm+quantize` looped on `T>1K`; 2-bit LM/draft head screen only compressed already-NVFP4 `0.56 B/w` head `1.80×` and regressed `+5.25–6.77 ms/r` / `-114K` KV; Qwen4 in-graph `gdn_replay_stash`/`ple` + `SoloCond While` added `+0.24–0.43 ms/r` over baseline `660be42`.)*
- **Basalt `fb960fa5ed` `keep_tree` on Divergence** (`dflash_impl.h`, `LUMENFOLD_DFLASH_KEEP_TREE_ON_DIVERGE=1`): Retains a full-accept winning DFlash-2 tree when a prompt-lookup suffix copy diverges (`empirical_accept_rate < 0.96`). *(Note: `LUMENFOLD_QWEN4_L2_PRELOAD` is wired as opt-in default `0` — `__ldcg` competed with MoE DRAM reads on single-GPU 5090.)*
- **Lazy Zero-Floor Memory & Cross-Restart NVMe `prefix_index.v1.bin`** (`0b16c18`, `3e38b82`, `host_tier_impl.h`): Lazy zero-floor `GpuPrefixStorage` and dynamic `PrefillGraphFamily` growth gated on real free VRAM with pressure eviction; host cache auto-clamped to live `MemAvailable` (`8.60 GiB` on a 35 GiB WSL2 VM); decoupled NVMe disk tier with persistent **`prefix_index.v1.bin`** manifest + model-signature validation restoring **`29` Glimmer (`4.14 GiB`)** and **`14` Qwen4 (`1.37 GiB`)** indexed prefixes across restarts (`0 skipped`).

*(Prior `v5`/`v7` milestones retained: `v7` `22c2a3e` `B=2/4/8` DFlash promotion, `LUMENFOLD_DFLASH_HEAD_TOPK_MAX_COLS=16` W4A4 routing, `{32,64,128}` prewarm, live `frontier_u` `48K` tree cutoff; `v5` `eb53930` `W16` 1× KV scan, `nvfp4_window_gemm`, Cluster DSMEM `reduce_ks + ablate`, `C=64` smooth taper.)*

---

## 4. Verification Methodology & Anti-Cheating Disclosure

All measurements below are reported verbatim from live **RTX 5090 (32,607 MiB)** runs, separating **`perf/dignity-v8` (`2026-12-27`, 3-seed `:5094` + Mac `:8780`)** from dated **`v7` (`dd490e39` / `22c2a3e`)** and **`v5` (`43f08f09` / `eb53930`)** historical baselines:

1. **Binary Provenance & Full 15-Target ODR Build**: After `adaptive_dflash.h` (`kArms` 6→7) and `host_tier_impl.h` (`DiskManifestMeta`) header updates, **all 15** `targets/*/impl/variant.cpp.o` TUs were rebuilt cleanly into `liblumenfold.so` (zero stale-TU ODR mixing). Prior `v7`/`v5` runs enforced strict `/proc/$PID/maps` + `/proc/$PID/exe` SHA-256 assertions (`5/5 v7`, `3/3 v5`, `OVERALL: PASS`, `0` CUDA/OOM/segfault errors).
2. **Dual-Source Ground Truth & Zero Cache Cheating**: Every cold probe clears prefix caches and asserts `cache=0` in server logs; shared-prefix tests explicitly report `cache=3,493`. All `perf/dignity-v8` daily chat/agent runs use **full thinking ON (`--thinking-retention all`)** and **zero artificial truncation**.
3. **Real Non-Repetitive Corpus & Strict Workload Separation**: The dated `1K–172K` ladder and `>114K` needles use real Python 3.12 stdlib `.py` modules (zero repeated filler). Daily chat (`chat_zh`, `chat_en`, `prose`, `zh_long_*`) is strictly separated from structured JSON (`struct`) and verbatim copy (`verbatim_copy`).
4. **Transparent Trade-Offs & Hardware Boundaries**:
   - **`LUMENFOLD_DFLASH_FUSEDBLOCK` & `LUMENFOLD_QWEN4_L2_PRELOAD` stay default `0` (OFF)**: Enabling `FUSEDBLOCK=1` on Qwen4 regressed `-15%` due to `32× disarm(resolve)`; enabling `L2_PRELOAD=1` (`__ldcg`) competed with MoE DRAM reads on single-GPU 5090 (`0` beat `1`: `zh_t1 414.6 vs 378.0`, `conv_t0 432.5 vs 410.9`, `struct_t0 688.0 vs 608.8`, `B=8 1,123.5 vs 1,060.6 tok/s`).
   - **Resident MXFP8 ViT VRAM trade-off**: Keeping Muse-Glimmer's ViT resident adds `1,208.9 MiB` VRAM, shifting idle `kv_capacity_tokens` from `2,834,432` (`--offload-vision`, `10.72 GiB` free at `v5`) to **`2,064,384`** (`2×` native `1M`, `6.48 GB` free) while eliminating per-image load latency (`36.5×` cold speedup). Pass `--offload-vision` explicitly if extra KV capacity outweighs image latency.
   - **`Qwen4` 32 GiB `1M` Envelope & Ablation**: `Qwen4-35B-A3B-UNCENSORED-NVFP4` (`21.19 GiB` weights, `1,179,648` idle auto KV, `5.87 GB` free on `v8`) bakes uncensoring into its weights (`0` bundled ablation tensors, `has_ablation=false`). Full `1M` prefill + workspace + `512 MiB` headroom exceeds 32 GiB pure VRAM — use DDR5/NVMe tiering or cap `--max-model-len`.
   - **Persistent L3 NVMe Scope**: `prefix_index.v1.bin` re-hydrates indexed disk prefixes across cold restarts (`29` Glimmer / `14` Qwen4 verified, `0 skipped`); `v5`/`v7` notes stating no cross-restart auto-hydration apply strictly to those earlier builds.
   - **Sampling Mode A/B (`v7` `dd490e39`)**: Default Mode A (`LUMENFOLD_DFLASH_TREE_SEQUOIA=0`, `ALLOW_UNCOUPLED_T=1`) led overall (`246.1` vs `232.1` Sequoia / `212.5` SoloCond), winning `Agent_28K_T1.0` (`266.0` vs `219.2`/`213.6`), `conv_T0.6` (`271.6`), and `prose_T0.6` (`216.6`).

---

## 5. RTX 5090 Verified Benchmarks (`perf/dignity-v8` `2026-12-27` + Dated `v5`/`v7` Baselines)

Default launch via `launch-engine` (`resolve-model.py --probe`): `--vision --vision-fp8 --max-num-seqs auto --max-model-len auto --kv-capacity auto --elastic-kv --kv-admission ondemand --kv-cache-dtype nvfp4 --enable-prefix-caching --spec dflash --spec-adaptive --thinking-retention all --control-port 5095` (`Glimmer`: `--draft-tokens 15 --tool-call-parser muse_glimmer`, 104 ablation ON; `Qwen4`: `--draft-tokens 7 --lm-head-draft`, `LUMENFOLD_DFLASH_Q4=1`, `LUMENFOLD_QWEN4_DFLASH_TAP=next`, `LUMENFOLD_DFLASH_FUSEDBLOCK=0`).

### 5.1 Latest Verified Results (`perf/dignity-v8` · `2026-12-27`, 3-Seed `:5094` + Mac `:8780`)

#### Muse-Glimmer-1.5-30B-Uncensored-NVFP4 (`kv_cap=2,064,384`, `vram_free=6.48 GB`, MXFP8 ViT `1,208.9 MiB` resident)

| Workload / Gate | Metric / Result | Detail & vs Dec 23 Baseline |
|---|---|---|
| `_MEAN` (Wave 4 aggregate) | **`343.9 tok/s`** | `4.81 tpr`, `14.04 ms/r` (vs Wave 3 `323.9 / 14.36 ms/r`, **`+6.2%`**) |
| `chat_en` (`T=1.0, p=0.95, k=64`, full thinking) | **`266.8 tok/s`** | `3.75 tpr`, `14.04 ms/r` (Wave 3: `245.3`) |
| `chat_zh` / `zh_short_512` (`T=1.0`, full thinking) | **`236.9` / `239.1 tok/s`** | `3.30 tpr, 13.95 ms/r` / `13.82 ms/r` (Wave 3 `chat_zh`: `239.1`) |
| `zh_long_2560` / `zh_long_5120` (`T=1.0`, full thinking) | **`235.0` / `213.6 tok/s`** | `14.29` / `14.42 ms/r` (vs Dec 23 `zh_long_2560 215.4`, **`+9.1%`**) |
| `cu_img` (`1280×720`, `T=1.0, p=0.95, k=64`) | **`315.9 tok/s`** | `4.56 tpr`, `14.44 ms/r` (Wave 3: `307.2`) |
| `agent_t1` (`T=1.0` tool call) | **`264.2 ms`** | Full thinking ON (Wave 3: `255.0 ms`) |
| `struct_t0` / `struct_t0_512` (`T=0.0` JSON) | **`555.9` / `563.7 tok/s`** | `7.63 tpr, 13.73 ms/r` / `13.54 ms/r` (vs Dec 23 `450.9`, **`+23.3%`**) |
| Short-follow-up Split-KV (`53K` / `101K`, `T=0.0`) | **`2.43–2.53×` / `1.42–2.54×`** | `53K`: `new_128 186.3→73.7 ms`, `new_256 175.7→72.3 ms`; `101K`: `new_64 149.0→103–107`, `new_128 251.7→105–122`, `new_256 254.3→97–103 ms` (`match=True`; 1-time cold capture `~570–626 ms`) |
| Vision `1280×720` TTFT (MXFP8 ViT + `MuseGridCache`) | **`305 ms` cold / `212.7 ms` fresh** | Cold `11,128→305 ms` (`36.5×`); fresh `6,796→212.7 ms` (warm `110 ms`, pure ViT `102.7 ms`) |
| Vision `1920×1080` TTFT (FP8 `D=96` @ `>=6144` patches) | **`450 ms` fresh / `209 ms` warm** | Fresh `482.7→450 ms`; pure ViT `241 ms` (Wave 3: `449/239 ms`) |
| Vision `T=0.0` bbox accuracy (byte-identical) | **PASS** | `1080p`: `{"x":108,"y":128,"width":74,"height":43}`; `720p` `(210,140,140,44)` red btn: `{"x":210,"y":139,"width":145,"height":46}` |
| Shared-prefix multi-branch (`3,493t`, `cache=3,493`, `T=1.0`) | **`B=1 338.9` / `B=2 491.0` / `B=4 903.4` / `B=8 1,244.2 tok/s`** | `B=4 sum_dec=1,157.4`; `B=8 sum_dec=1,814.6` (Wave 3 `B=8`: `1,176.1`) |
| Cross-restart NVMe `prefix_index.v1.bin` | **`29` prefixes (`4.14 GiB`, `0 skipped`)** | Cold `11,312t`: **`848 ms → 175 ms` (`4.85×`)** |
| Uncensored / Ablation check (104 FP32 vectors ON) | **PASS** | Wave 4: `refused=False, completion_tokens=2048` (Wave 3: `1767`) |
| Doorbell boundary (`+1` lookahead KV page) | **`0` `disarm(trim_kv)`** | Across `818` active decode rounds |
| Cold prefill (`4ff2c97`, 1-pass FP4 quantize `T>16`) | **`6/6` faster (`-2.3%` to `-9.3%`)** | `512: 70.0→66.5 ms`, `2K: 242.0→239.5 ms`, `4K: 399.5→397.0 ms`, `16K: 1,859.0→1,814.0 ms`, `32K: 4,033.5→3,923.0 ms`, `64K: 9,420.0→9,142.5 ms` (`-277.5 ms`, `12/12` needle, exact `T=0.0` parity) |
| **Wave 6 CUDA 13.5 rebuild (`91e1f43`, default env)** | **`B=8` `1,370.3 agg` / `2,167.3 sum_dec`** | vs `cu130_rt`: `B=4` `861.1→939.0` (`sum 1,072.9→1,293.3`, `+20.5%`), `B=8` `1,241.4→1,370.3` (`sum 1,811.4→2,167.3`, `+19.6%`), `agent_t1` `211.4→198.4 ms`, `chat_zh` `14.37→14.01 ms/r`, `cu_img` `14.78→14.11 ms/r`, `struct_t0` `14.17→13.65 ms/r` (`413.1 tok/s`), `_MEAN` `14.37→13.98 ms/r`; prefill `512: 67→64`, `4K: 415→391`, `16K: 1,594→1,546`, `32K: 4,028→3,985 ms`, `65K: 9,325→9,342 ms`; `720p` warm `104 ms`, `1080p` warm `203 ms`; `kv_cap=2,064,384`, `5/5` parity + `lp=(167,20,True)` + `5/5` needle |

#### Qwen4-35B-A3B-UNCENSORED-NVFP4 (`kv_cap=1,179,648`, `vram_free=5.87 GB`, `host_cache=8.60 GiB` auto-clamped)

| Workload / Gate | Dec 23 Baseline | Wave 3 / Wave 4 (`L2_PRELOAD=0` def.) | Gain & Detail |
|---|---:|---:|---|
| `prose_t1` (`T=1.0`) | `395.8 tok/s` | `425.8` / **`425.3 tok/s`** | **`+7.5%`** (`5.32 ms/r` Wave 4) |
| `zh_t1` (`T=1.0`) | `370.0 tok/s` | `427.4` / **`414.6 tok/s`** | **`+12.1–15.5%`** (`5.14 ms/r` Wave 4) |
| `conv_t0` (`T=0.0`) | `394.8 tok/s` | `426.1` / **`432.5 tok/s`** | **`+9.5%`** (`5.10 ms/r` Wave 4) |
| `struct_t0` (`T=0.0`) | `627.2 tok/s` | `676.5` / **`688.0 tok/s`** | **`+9.7%`** (`5.92 ms/r` Wave 4) |
| Vision `1280×720` (`VisionTowerGridCache`, `-28 H2D`) | `214.3 ms` fresh | **`121.0 ms` fresh** | **`-43.5%`** (cold `445 → 163 ms`, steady `99–101 ms`, warm `12 ms`) |
| Shared-prefix `B=8` | `1,062.7 tok/s` | `1,175.5` / **`1,123.5 tok/s`** | **`+5.7–10.6%`** (`sum_dec=1,503.0` Wave 4) |
| Cross-restart NVMe `prefix_index.v1.bin` | — | **`14` prefixes (`1.37 GiB`, `0 skipped`)** | Restored across cold restart; `yarn_enabled=false` |
| **Wave 6 `MOE_FAST_TOPK` + CUDA 13.5 (`91e1f43`)** | `Q_base` (`cu130`): `5.21/5.14/5.17/5.82 ms/r` | **`4.92/4.69/4.79/5.45 ms/r`** | **`-5.6% / -8.8% / -7.4% / -6.4%`** (`zh 421.7`, `conv 460.8`, `struct 653.4 tok/s`); `720p` avg **`128.3 ms`** (`[187,99,99]`); `B=4` `639.0→670.1` (`sum 814.8`), **`B=8` `954.0→1,095.5` (`+14.8%`, `sum 1,321.4`)**; `kv_cap=1,179,648`, `5/5` parity |

### 5.2 Historical Dated Baselines (`v5` `43f08f09` / `v7` `dd490e39` · `22c2a3e`, `--offload-vision` on Glimmer)

> [!NOTE]
> The charts and tables below are preserved verbatim from dated **`v5 RC` (`43f08f09`)** and **`v7` (`dd490e39` / `22c2a3e`)** full-matrix sweeps (`cache=0` verified before every cold probe, `--offload-vision` on Muse-Glimmer at that time). They document the `1K–200K` prefill/decode ladder, `>114K` needles, and `C=1..64` scaling envelopes prior to the Dec 27 resident-MXFP8-ViT / Wave 2–3 upgrade.

![RTX 5090 Dual-Flagship Benchmark Comparison (v5 RC baseline)](docs/assets/dual-model-5090.svg)

#### Single-Stream (`v5` `43f08f09` & `v7` `dd490e39`, `B=1`, `cache=0`)

| Model | Fixture & Regime *(Strict Label)* | `n` | In / Gen | `v5` Server Mean / Med (`Min–Max`) tok/s | Client Med | `tpr` | `ms/r` | Notes / Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Glimmer-1.5** | `conv` (`T=0.0`, `low`) | 2 | `164` / `512` | **316.80** / **316.8** (`313.7–319.9`) | 306.3 | 4.44 | **14.02** | `+23.5` vs `v3` (`293.3`), `r1==r2` exact |
| **Glimmer-1.5** | `conv` (`T=0.6, p=0.95, k=20`, `low`) | 3 | `164` / `512` | **276.43** / **264.8** (`256.1–308.4`) | 255.7 | 3.87 | **14.02** | `v7` guard: `271.6` (`253–300`); beats Sequoia & SoloCond |
| **Glimmer-1.5** | **`Agent_28K_T1.0`** (`24.3K`, `T=1.0, k=64`, `v7`) | 3 | `24.3K` / `512` | **266.00** / **259.5** (`249–290`) | — | **4.03** | **15.14** | Mode A default (`+21.3%` vs Sequoia `219.2`, `+24.5%` vs SoloCond `213.6`) |
| **Glimmer-1.5** | `prose` (`T=0.6, p=0.95, k=20`, `low`) | 2 | `148` / `512` | **218.30** / **218.3** (`207.8–228.8`) | 210.4 | 3.04 | **13.95** | `v7` guard: `216.6`; beats Basalt `199` (`+8.8–9.7%`) |
| **Glimmer-1.5** | `zh` (`T=0.0`, `low`, Chinese) | 2 | `168` / `512` | **218.40** / **218.4** (`216.2–220.6`) | 210.3 | 3.04 | **13.92** | `v7` guard: `218.2` (`r1==r2` exact) |
| **Glimmer-1.5** | `struct` (JSON 200-obj, `T=0.0`, `low`) | 2 | `223` / `1024` | **893.60** / **893.6** (`892.8–894.4`) | 868.9 | 12.48 | **13.97** | `v7` guard: `880.2` (`r1==r2` exact vs `v3` `1,018.3`) |
| **Glimmer-1.5** | `verbatim_copy` (Verbatim Long-Copy, `v7`, `T=0.0`) | 2 | `702` / `512` | **1,124.90** / **1,124.9** | — | **14.19** | **12.62** | `v5`: `1,119.9`, `r1==r2` exact |
| **Qwen4-35B** | `conv` (`T=0.0`, `SoloCond`) | 3 | `48` / `512` | **464.93** / **500.0** (`372.6–522.2`) | 485.4 | 2.64 | **5.72** | Peak `522.2 tok/s` |
| **Qwen4-35B** | `conv` (`T=0.6, p=0.95, k=20`, `SoloCond`) | 3 | `48` / `512` | **469.00** / **494.6** (`404.3–508.1`) | 481.4 | 2.70 | **5.78** | Peak `508.1 tok/s` |
| **Qwen4-35B** | `prose` (`T=0.0`, `SoloCond`) | 2 | `29` / `512` | **390.15** / **390.2** (`384.2–396.1`) | 377.4 | 1.98 | **5.09** | Sub-5.1 ms/round |
| **Qwen4-35B** | `struct` (JSON 200-obj, `T=0.0`) | 2 | `108` / `1024` | **1,023.25** / **1,023.3** (`1,016.2–1,030.3`) | 998.4 | 7.05 | **6.89** | `1,000+ tok/s` structured JSON |

#### Real Python 3.12 Long-Context Ladder (`1K–172K`, `W16` 1× KV Scan) & `>114K` Needles (`v5`/`v7`, `T=0`, `cache=0`, `YaRN=OFF`)

![Long-Context Cold Prefill and Decode Curve (v5 RC baseline)](docs/assets/prefill-curve.svg)

| Point & Regime | Actual Tok | Client / Server TTFT | Server PP (tok/s) | Client / Server TG | `tpr` (`acc%`) | `ms/r` | Highlights |
|---|---:|---:|---:|---:|---:|---:|---|
| Glimmer `1K` (`PackedTree`) | `1,046` | `186.1` / `166 ms` | `8,548.2` | `301.8` / **303.7** | 4.38 (24.7%) | **14.42** | `-1.27 ms/r` vs `v3` |
| Glimmer `4K` (`PackedTree`) | `3,401` | `346.8` / `319 ms` | `12,324.3` | `254.7` / **254.6** | 4.06 (21.7%) | 15.95 | `4K_switchback`: `269.3` (SHA exact) |
| Glimmer `8K` (`PackedTree`) | `7,815` | `574.2` / `549 ms` | **15,619.2** | `269.8` / **271.0** | 4.10 (21.3%) | **15.13** | `+30.0 tok/s` vs `v3` |
| Glimmer `16K` (`PackedTree`) | `17,071` | `1,194.5` / `1,167 ms` | `15,376.7` | `272.7` / **272.0** | 4.23 (23.0%) | **15.55** | `+13.8 tok/s` vs `v3` |
| Glimmer `32K` (`PackedTree`) | `31,597` | `2,284.9` / `2,256 ms` | `14,501.0` | `227.1` / **228.8** | 3.71 (19.9%) | **16.22** | `-1.90 ms/r` vs `v3` |
| Glimmer `64K` (`Boundary`) | `48,878` | `3,829.3` / `3,767 ms` | `13,293.5` | `208.0` / **199.6** | 3.07 (28.2%) | **15.38** | Beats `v3` (`197.6`) |
| Glimmer `127K` (`SoloCond >=48K`) | `126,593` | `13,573.7` / `13,538 ms` | `9,458.0` | `165.6` / **167.5** | 2.80 (27.6%) | **16.72** | `W16` 1× KV scan |
| Glimmer `172K` (`SoloCond >=48K`, `v7`) | `172,317` | `21,816.3` / `21,742 ms` | `7,970–8,000` | **206.1** / **209.8** | 3.41 (35.2%) | **16.25** | `v5`: `196.3`; `v3`: `181.9` |
| Glimmer `135K` Needle (`PASS`) | `134,934` | `15,081.7` / `15,049 ms` | `9,066.1` | `346.2` / **339.8** | 5.89 (41.1%) | **17.33** | `in_content=True` |
| Qwen4 `114K` Needle R1 / R2 (`2/2 PASS`) | `114,447` | `4,216.9` / `4,226.7 ms` | **27,756 / 27,679** | `225.7` / **331.2** → `236.8` / **352.7** | `2.05` / `2.47` | **8.66 / 7.00** | `in_content=True` |

![Single-Round Decode Anatomy (v5 RC baseline)](docs/assets/round-anatomy.svg)

**`v7` English Prose Long-Context Ladder (`Muse-Glimmer-1.5`, `1K–200K`, `TG=128`, `cache=0`, `dd490e39`):**

| Context (`Actual Tok`) | `T=0.6` `srv_dec` (`tpr / ~k / ms/r`) | `T=0.0` `srv_dec` (`tpr / ~k / ms/r`) | `T=0.0` PP (tok/s) | Route |
|---|---:|---:|---:|---|
| `1K` (`1,199t`) / `4K` (`4,390t`) | `300.8` (`4.38 / 14.56`) · `275.8` (`4.20 / 15.23`) | `391.2` (`5.52 / 14.11`) · `263.4` (`3.97 / 15.07`) | `8,628` · `13,539` | `PackedTree M=16` |
| `8K` (`9,540t`) / `16K` (`19,037t`) | `252.9` (`3.94 / 15.58`) · `235.3` (`3.74 / 15.89`) | `251.7` (`3.85 / 15.30`) · `222.7` (`3.60 / 16.16`) | `14,937` · `15,009` | `PackedTree M=16` |
| `32K` (`37,741t`) / `64K` (`80,395t`) | `225.9` (`3.71 / ~13.8 / 16.42`) · `190.1` (`3.07 / 16.15`) | `199.7` (`3.23 / ~13.9 / 16.17`) · `200.4` (`3.32 / 16.57`) | `14,053` · `11,333` | `32K`: `PackedTree` · `64K`: `SoloCond` |
| `131K` (`165,360t`) / `200K` (`253,804t`) | `155.9` (`2.57 / 16.48`) · `153.9` (`2.68 / 17.41`) | `145.8` (`2.38 / 16.32`) · `155.0` (`2.68 / 17.29`) | `8,135` · `6,271` | `SoloCond >= 48K` |

### 5.3 Zero-Restart Elastic Concurrency (`v5`/`v7` Baselines, `Glimmer B=1..8` & `Qwen4 C=16 / 32 / 64`)

![Zero-Restart Elastic Concurrency Scaling (v5 RC baseline)](docs/assets/concurrent-throughput.svg)

| Model & Batch | `E2E tok/s` | `decWin tok/s` | `sum_srv` | `wall` | `TTFT p50 / p95 / max` | `slot / freeMin` | `tpr / ms/r` | Highlights |
|---|---:|---:|---:|---:|---|---|---:|---|
| Glimmer `HiAcc_Verb B=1 / 2` (`v7`, `~1.4K, 128t`) | `360.3 / 550.6` | `969.0 / 1,609.5` | `912.1 / 1,578.5` | `0.355 / 0.465 s` | `223 / 306 ms` | — | `12.70 / 13.40` (`13.9 / 17.0 ms/r`) | `B=2` `w=15` promoted (`+50.3%` vs `v6`) |
| Glimmer `HiAcc_Verb B=4 / 8` (`v7`, `~1.4K, 128t`) | `727.0 / 904.2` | `2,413.5 / 4,325.9` | `2,406.8 / 4,808.8` | `0.704 / 1.132 s` | `492 / 897 ms` (max) | — | `11.55 / 13.40` (`19.2 / 22.3 ms/r`) | `5.27×` scaling, `0` TTFT stall |
| Glimmer Python Cold `B=2` (`v5`, `~1.2K, 128t`) | `264–276` | `400–411` | `421.4–430.6` | `0.927–0.968 s` | `305–328 ms` (flat) | — | `3.04–3.67` | `0` stalls (`66/256 MiB` graphs) |
| Glimmer Python Warm `B=1 / 2 / 4` (`v7`, `128t`) | — | `253 / 338 / 701` | `254.0 / 351.3 / 777.9` | — | `218 / 300 / 564 ms` (p50) | — | `15.0 / 16.0 / 14.6 ms/r` | Smooth sub-16 ms/r (`v5`: `224 / 440 / 705`) |
| Glimmer Python Warm `B=8` (`v7`, `128t`) | `580.9` | `1,099–1,103` | `1,381.2` | `1.763 s` | `832–835 ms` | — | `3.18 / 18.4 ms/r` | `v5`: `1,352.6` |
| Qwen4 `conv C=16 / 32` (`v5`, `T=1.0, 256t`) | `1,351.6 / 1,923.5` | `1,577.3 / 2,541.5` | `2,006.6 / 3,402.7` | `3.030 / 4.259 s` | `438 / 1,051 ms` (max) | `2,344/4,299 · 3,322/3,273 MiB` | `2.46/19.57 · 2.37/22.29` | All `dflash`, `pre=0` |
| Qwen4 `conv C=64` (`v5`, `T=1.0, 256t`) | `2,159.7` | `3,447.5` | `4,812.0` | `7.586 s` | `2,834 / 2,972 / 2,986 ms` | `5,346 / 1,243–1,437 MiB` | `2.27 / 30.30` | `v7` guard: `2,004.2 E2E / 3,484.4 decWin` (`64/64 dflash`) |
| Qwen4 `struct C=16 / 32` (`v5`, `T=0, 256t`) | `2,521.7 / 3,140.8` | `2,900.5 / 3,974.7` | `4,042.6 / 4,728.9` | `1.624 / 2.608 s` | `213 / 550 ms` (max) | `2,346/4,281 · 3,388/3,239 MiB` | `5.13/20.28 · 3.05/20.65` | All `dflash`, `pre=0` |
| Qwen4 `struct C=64` (`v7`, `T=0, 256t`) | `4,082.8` | `5,861.8` | `7,936.9` | `4.013 s` | `1,218 / 1,220 / 1,223 ms` | `5,346 / 1,363 MiB` | `64/64 dflash` | `5 ms` TTFT spread (`v5`: `3,964.9 E2E / 5,954.4 dW`) |

### 5.4 Feature Gates, Chaos Dogfood, 3-Tier Cache & Terminal Captures (`v5` RC `43f08f09` Baseline)

![Production Resilience & Lossless Verification Audit (v5 RC baseline)](docs/assets/multi-tenant-dogfood.svg)

- **Option A & Core Gates (`v5` `43f08f09`, Glimmer)**: Boot `16.30 s`, idle `mapped_slot_vram_bytes=0`; Option A (`"Say OK."` `144t` default vs `155t (+11t)` with explicit `current_date`); tools `PASS` (`get_weather`, `226 ms`); `logprobs=true` `PASS` (`40` finite, `387.9 tok/s`).
- **Chaos Dogfood + `/v1/control/qos` + In-Flight Cancel (`21.08 s`)**: `10/10` non-cancelled `HTTP 200` (`140,656t` needle `PASS` + `6×` chat + `2×` vision + `1×` VIP `priority=100`); `3/3` in-flight cancels (`finish=cancelled`, `0.35–0.46 s`); VIP TTFT `170.2 ms`; `:5095` control poll `p95=0.55 ms`; `0` preemptions.
- **In-Process 3-Tier Cache (`v5` `43f08f09`, `T=0.0`, `TG=128`)**:
  - **Glimmer-1.5** (`4,273t`): `park`/`thaw` L2 `1.95`/`6.60 ms`, L3 `2.25`/`106.0 ms`; client TTFT `385.6 → 29.9 / 25.6 / 26.4 ms`; **6/6 bit-exact PASS** (`89c10ef8d0aeef68`).
  - **Qwen4-35B** (`B4 --spec off`, `3,498t`): `park`/`thaw` L2 `2.17`/`5.20 ms`, L3 `2.05`/`74.24 ms`; client TTFT `179.0 → 8.4 / 7.0 / 6.3 ms`; **6/6 bit-exact PASS** (`f63889409b4ab44d`).

#### Historical Terminal Captures (`v5` RC `43f08f09`)

![Muse-Glimmer-1.5 Verified v5 Terminal Benchmark](docs/assets/terminal_bench_glimmer_v5.png)

![Qwen4-35B-A3B Verified v5 Terminal Benchmark](docs/assets/terminal_bench_qwen4_v5.png)

---

## 6. Bitter-Lesson Control Plane (`/v1/control/*`)

Served on `--control-port N` (dedicated 16-thread HTTP socket; full schemas in [docs/control-plane.md](docs/control-plane.md)):

| Endpoint | Role |
|---|---|
| `GET /health` | Liveness (`200` / `503`) |
| `GET /v1/control/telemetry` | 27 exact fields (`kv_capacity/used/free_tokens`, `kv_page_size`, `yarn_enabled`, `max_num_seqs_auto`, `virtual_slot_capacity`, `mapped_slot_vram_bytes`, VRAM/DDR5/NVMe footprints & restore counters) |
| `GET /v1/control/sessions` | Lists all named sessions (`running \| retained_vram \| parked_host \| parked_disk`) and tier bytes |
| `POST /v1/control/sessions/{id}/park` | `{"target": "host"\|"disk", "preempt": false\|true}` — offloads VRAM (`409` if running without `preempt:true`) |
| `POST /v1/control/sessions/{id}/thaw` | `{"target": "host"\|"vram"}` — pre-warms cold session (`409` if tight; zero implicit named evictions) |
| `DELETE /v1/control/sessions/{id}` | `?tier=vram\|host\|disk\|all&force=false\|true` — destroys session and frees VRAM/DDR5/NVMe |
| `GET /v1/control/requests` | Active & queued requests (`priority`, `session_id`, token counts) |
| `POST /v1/control/requests/{id}/priority` | `{"priority": int32}` — live queue reordering (`priority DESC, arrival_seq ASC`) |
| `DELETE /v1/control/requests/{id}` | `?park=host\|disk\|none` — cancels queued/running request (`499` / `finish_reason="cancelled"`) |
| `POST /v1/control/prefix-cache/clear` | `{"tier": "vram"\|"host"\|"disk"\|"all"}` — clears unborrowed anonymous prefixes; preserves named sessions |
| `GET / POST /v1/control/qos` | In-batch VIP QoS isolation (`vip_priority_threshold`, `isolate_vip_batch`, `background_decode_stride`, `background_prefill_chunk_cap`, `defer_background_prefill`) + live counters |

---

## 7. Quick Start

### 7.1 Build & Convert

Requires NVIDIA `sm_120a`/`sm_90a`/`sm_89`, **CUDA Toolkit `>= 13.0`**, Linux/WSL2 (`cmake ninja-build libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`), and Python `>= 3.11` (offline conversion only).

```bash
# Build all 15 targets cleanly (use "89;90a;120a" for multi-arch; add sinfer / lumenfold-embed as needed)
cmake -S csrc -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLUMENFOLD_CUDA_ARCHS=120a
cmake --build build --target sinfer-serve sinfer_shared -j8

# Convert checkpoints
pip install -r requirements-convert.txt
PYTHONPATH=. python3 -m lumenfold.serve.convert.muse_glimmer.convert \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --dflash-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --ablation /path/to/abliteration_edit.safetensors --verify \
  --out /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold

PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint \
  --model /path/to/Qwen4-35B-A3B-NVFP4 --dflash-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --out /path/to/Qwen4-35B-A3B-UNCENSORED-NVFP4.lumenfold
```

### 7.2 Elastic Serve & Control Plane

> [!TIP]
> For multi-model deployments, the companion **Station** repo provides `resolve-model.py --probe` + `launch-engine` (`station/deploy/wsl/lumenfold/`), which inspect `.lumenfold` headers to auto-select `--vision-fp8`, `--draft-tokens`, `--tool-call-parser`, `--lm-head-draft`, `LUMENFOLD_DFLASH_Q4`, and `LUMENFOLD_QWEN4_DFLASH_TAP` with zero hardcoded model names.

```bash
# Direct launch (Muse-Glimmer-1.5; for Qwen4-35B-A3B set --draft-tokens 7, add --lm-head-draft, and export LUMENFOLD_DFLASH_Q4=1 LUMENFOLD_QWEN4_DFLASH_TAP=next)
./build/lumenfold-engine /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold \
  --served-model-name Muse-Glimmer-1.5-30B-Uncensored-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --vision-fp8 --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv \
  --kv-admission ondemand --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens 15 --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /var/cache/lumenfold/kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer --thinking-retention all

# OpenAI / Anthropic inference (:5094) — full thinking ON, zero truncation, optional per-request chat_template_kwargs.current_date
curl -sS http://127.0.0.1:5094/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5-30B-Uncensored-NVFP4","priority":100,"session_id":"planner-42","messages":[{"role":"user","content":"Compare B-trees and LSM trees."}]}'

curl -sS http://127.0.0.1:5095/v1/control/telemetry
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/park -H "Content-Type: application/json" -d '{"target":"host"}'
curl -sS -X POST http://127.0.0.1:5095/v1/control/sessions/planner-42/thaw -H "Content-Type: application/json" -d '{"target":"vram"}'
curl -sS -X POST http://127.0.0.1:5095/v1/control/qos -H "Content-Type: application/json" \
  -d '{"vip_priority_threshold":50,"isolate_vip_batch":true,"background_decode_stride":4,"background_prefill_chunk_cap":256,"defer_background_prefill":true}'
```

---

## 8. Key Flags, Runtime Env Vars & Verification

| Flag / Env Var | Default | Purpose |
|---|---|---|
| `--control-port N` | `0` (off) | Isolated `/v1/control/*` + `/health` socket (16 threads) |
| `--max-num-seqs auto`, `--max-model-len auto`, `--kv-capacity auto` | elastic | `128` VMM lanes (`floor_slots=0`), native `1M` (`YaRN=OFF`), auto KV (`--kv-admission ondemand`) |
| `--template-date` / `--no-template-date` / `LUMENFOLD_TEMPLATE_DATE` | `0` (off) | Option A cross-midnight prefix-cache survival (disables implicit `strftime_now()`; per-request opt-in via `chat_template_kwargs.current_date`) |
| `--kv-cache-dtype`, `--spec`, `--draft-tokens`, `--spec-adaptive` | `auto` / off | `nvfp4`/`fp8`/`int8`/`bf16` KV; `dflash`/`mtp` + 7-arm `SoloRoutePolicy` (`M=16` default, `4.2/4.8` tpr → `M=24/32`) |
| `--lm-head-draft` | off | Draft-vocab head acceleration (enabled automatically for `qwen4exp` by Station `launch-engine`) |
| `--ablation-file`, `--ablation-scale`, `--no-ablation` | bundled `1.0` | FP32 directional ablation (SM120 Cluster DSMEM fused `reduce_ks + ablate`, isolated in prefix keys) |
| `--vision`, `--vision-fp8`, `--offload-vision` | off | C++ ViT; `launch-engine` defaults to resident **`--vision-fp8`** (MXFP8) on both flagships (`--offload-vision` remains opt-in) |
| `LUMENFOLD_MUSE_VISION_FP8_ATTN_MIN_PATCHES` | `6144` | Patch threshold routing Muse-Glimmer ViT to SM120 FP8 `D=96` attention |
| `LUMENFOLD_VISION_OUTPUT_CACHE_MIB` | `1024` *(Station)* | In-memory vision encoder output cache (MiB) |
| `LUMENFOLD_DFLASH_ABLATION_ALIGN` | `1` *(when bundled)* | Aligns DFlash-2 draft conv/RMSNorm via `dflash_conv_rmsnorm_kernel<true>` (no-op when no ablation vectors exist) |
| `LUMENFOLD_DFLASH_SAMPLED_DRAFTS` | `1` *(Station)* | Enables sampled speculative drafting under `T > 0` |
| `LUMENFOLD_DFLASH_Q4` | `1` *(Qwen4 launcher)* | Uses 4-bit quantized DFlash-2 path on `qwen4exp` |
| `LUMENFOLD_QWEN4_DFLASH_TAP` | `next` *(Qwen4 launcher)* | Reuses `next` hidden tap across Qwen4 DFlash-2 feature layers (Layer 1 PLE unaffected) |
| `LUMENFOLD_DFLASH_FUSEDBLOCK` | `0` (off) | Keep `0` on Qwen4 (enabling regressed `-15%` due to `32× disarm(resolve)`) |
| `LUMENFOLD_MOE_FAST_TOPK` | `1` *(unset=ON)* | Enables SM80+/SM120 `redux.sync` alive-bitmask top-k MoE routing (`91e1f43`, `Q_base`→`cu135_built` `-5.6%` to `-8.8%` `ms/r`; `0` reverts) |
| `LUMENFOLD_GLIMMER_FUSED_FP4_PREFILL` | `1` *(unset=ON)* | Enables SM120 single-pass coalesced W4A4 activation quantizer for `T>16` (`4ff2c97`; `0` reverts to legacy per-group kernel) |
| `LUMENFOLD_GQA_NVFP4_LONG_SPLIT_MAX_WIDTH` | `320` | Routes `width=33..320` Glimmer `NVFP4` global layers at `>=32K` ctx to Split-KV tiles (`capy-flash v0.21.0`, `1.42–2.54×` TTFT) |
| `LUMENFOLD_DFLASH_KEEP_TREE_ON_DIVERGE` | `1` (on) | Retains full-accept winning DFlash-2 tree when a suffix copy diverges (`accept < 0.96`, Basalt `fb960fa5ed`) |
| `LUMENFOLD_QWEN4_L2_PRELOAD` | `0` (off) | Opt-in Qwen4 MoE `__ldcg` preload; default `0` because `1` competed with MoE DRAM reads on single-GPU 5090 |
| `--enable-prefix-caching`, `--prefix-cache-{host,disk}-gb` | off | L1 lazy zero-floor Radix + L2 `MemAvailable`-clamped DDR5 + L3 `O_DIRECT` `xxHash64` NVMe w/ persistent `prefix_index.v1.bin` |
| `LUMENFOLD_CHECKPOINT_MAX_CONCURRENCY` | `16` | Caps eager turn-checkpoint VRAM allocation under high-concurrency bursts (`-862` to `-924 MiB` at `C=64`) |
| `LUMENFOLD_SPARSE_MOE_TRTLLM_MIN_T` | `64` | Threshold routing large-batch Sparse MoE decode to SM120 TRT-LLM grouped CUTLASS kernels |
| `LUMENFOLD_NVFP4_WINDOW_GEMM` / `LUMENFOLD_NVFP4_FUSED_SOFTCAP` | `1` / `1` | Register-halved TMA Split-K (`96–124 regs`, `0` spills) & fused `out_mult + logit_softcap` |
| `LUMENFOLD_NVFP4_UNIFORM_SPLITS` / `LUMENFOLD_ATTN_BATCH_WAVES` | `1` / `1` | 64-key `UniformPages` (+ `W16` 1× KV scan) & 1-wave batched GQA clamp (`B > 1`) |
| `LUMENFOLD_SUFFIX_SPEC` / `LUMENFOLD_DFLASH_TREE_MAX_CTX` | `1` / `49152` *(dense)* | Conservative verbatim `SuffixAutomaton` drafter skip & dense `>= 48K` `SoloCond` routing on live `frontier_u` (`0` on QSA/GDN) |
| `LUMENFOLD_DFLASH_HEAD_TOPK_MAX_COLS` | `16` *(full)* / `64` *(shortlist)* | Caps full 202K NVFP4 fused A16 top-k to `<=16` cols so `B>=2` (`cols>=17`) routes to single-pass W4A4 `cuBLASLt` |
| `LUMENFOLD_DFLASH_TREE_SEQUOIA` / `LUMENFOLD_DFLASH_TREE_ALLOW_UNCOUPLED_T` | `0` / `1` | Mode A default (`266.0` on `Agent_28K_T1.0`); set `SEQUOIA=1` to opt into Sequoia sampling on short `T=1.0` chat |
| `LUMENFOLD_DFLASH_LOCAL_KV_FP8` / `LUMENFOLD_DFLASH_HOST_CODEBOOKS` | `0` / `0` | `0` keeps `BF16` DFlash local ring & GPU VRAM selector codebooks (`1` opts into FP8 / host fallback) |

- **Operational Notes**: `Muse-Glimmer-1.5` conversion expects ModelOpt `MIXED_PRECISION` safetensors (`NVFP4` MLPs + `W4A16_NVFP4` attn/head); under WSL2, host DDR5 cache is auto-clamped to live `MemAvailable` (`8.60 GiB` on a 35 GiB VM); `qwen4exp` carries ~50+ MiB BF16 GDN state per session (prefer `DELETE` + cold recompute for `< 2K` idle sessions); after header changes affecting `SoloRoutePolicy` or `host_tier_impl.h`, rebuild **all 15** `targets/*/impl/variant.cpp.o` objects together.
- **Suites**: [`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) · [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) · [`bench/dogfood_suite.py`](bench/dogfood_suite.py) · [`bench/soak_suite.py`](bench/soak_suite.py).

---

## 9. License & Upstream Attribution

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating Apache-2.0 extensions adapted from [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all), MIT kernels/utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE).

## 2026-12-29 SM120 Kernel Verification

Three disjoint SM120 CUDA kernels (`vision_attention_fp8.cuh`, `nvfp4_window_gemm.cuh`, and `gqa_attention_decode_d128_g16_w24.cuh`) were optimized with locked-clock CUPTI measurement, strict numerical parity, and independent verification (`kf verify --require-e2e`), then merged and rebuilt (`liblumenfold.so`, `lumenfold-engine`) on top of `55eaf18`.

### Microbenchmarks (RTX 5090, locked clocks, 3-repeat interleaved A/B)

| Kernel | File | Baseline (us) | Candidate (us) | Speedup | Unit Test |
| --- | --- | ---: | ---: | ---: | --- |
| FP8 Vision Attention | `vision_attention_fp8.cuh` | 522.16 | 416.41 | 1.254x | `sinfer_vision_attention_fp8_test` PASS (14/14) |
| NVFP4 Window GEMM | `nvfp4_window_gemm.cuh` | 80.70 | 66.94 | 1.206x | `sinfer_linear_nvfp4_a16_test` PASS |
| W24 GQA Decode | `gqa_attention_decode_d128_g16_w24.cuh` | 47.74 | 31.32 | 1.524x | `sinfer_gqa_attention_test` PASS |

### Controlled End-to-End Serving A/B (Muse-Glimmer-1.5-30B-Uncensored-NVFP4, 3-repeat, `T=0.0`, full thinking, zero truncation)

An earlier single-shot run (which included sampling and cold-start variance such as `+18.8%` `prose_en` and `+34.8%` `16K` prefill) has been replaced by this controlled 3-repeat `T=0.0` comparison. Medians are shown alongside all 3 raw samples.

| Metric | Stock `55eaf18` median [3 samples] | Combined `3ce8d58` median [3 samples] | Median Change |
| --- | ---: | ---: | ---: |
| `conv_t0` decode (tok/s) | 320.3 [344.2, 320.3, 318.9] | 349.0 [334.9, 349.2, 349.0] | +9.0% |
| `conv_t0` TTFT (ms) | 29.09 [113.74, 28.42, 29.09] | 28.09 [37.80, 28.08, 28.09] | -3.4% |
| `struct_t0` decode (tok/s) | 420.0 [420.9, 419.5, 420.0] | 455.4 [455.4, 455.6, 454.5] | +8.4% |
| `struct_t0` TTFT (ms) | 24.91 [43.07, 24.91, 24.42] | 29.47 [41.73, 24.03, 29.47] | +18.3% (cold R1/noise) |
| `agent_t1` tool call decode (tok/s) | 837.6 [837.6, 860.6, 815.9] | 896.4 [896.4, 872.4, 917.0] | +7.0% (identical SHA `0822e8a43dff6642`) |
| `agent_t1` TTFT (ms) | 25.18 [80.06, 23.43, 25.18] | 24.86 [75.54, 24.86, 23.30] | -1.3% |
| `32K` (~48K–51K tok) prefill pp (tok/s) | 11603.8 [13197.1, 11603.8, 11552.3] | 11672.0 [13054.9, 11672.0, 11555.5] | +0.6% (needle 3/3) |
| `32K` (~48K–51K tok) needle tg (tok/s) | 484.9 [502.2, 447.0, 484.9] | 577.9 [463.1, 609.7, 577.9] | +19.2% |
| `64K` (~97K–106K tok) prefill pp (tok/s) | 9901.7 [9901.7, 9833.2, 9937.7] | 10006.6 [10015.0, 10006.6, 9662.7] | +1.1% (needle 3/3) |
| `64K` (~97K–106K tok) needle tg (tok/s) | 452.2 [448.4, 455.4, 452.2] | 392.7 [482.1, 392.7, 350.7] | -13.2% (high variance, 44 disk spills) |
| Concurrency `B=4` `agg_e2e` (tok/s) | 687.0 [789.0, 687.0, 644.8] | 629.7 [629.7, 668.7, 598.7] | -8.3% (total_out 13.3K–15.5K vs 12.9K–13.8K) |
| Concurrency `B=4` `sum_decode` (tok/s) | 754.7 [824.0, 739.9, 754.7] | 795.6 [795.6, 766.2, 803.6] | +5.4% |
| Concurrency `B=4` TTFT p50 (ms) | 79.40 [189.87, 79.40, 73.12] | 73.41 [167.24, 73.41, 67.34] | -7.5% |
| Vision 720p fresh TTFT (ms) | 272.79 [317.13, 272.79, 265.29] | 306.46 [318.64, 306.46, 261.07] | +12.3% (overlapping ranges; err 1px) |
| Vision 720p fresh decode (tok/s) | 325.9 [331.9, 311.2, 325.9] | 326.1 [326.1, 350.3, 324.6] | +0.1% |
| Vision 1080p fresh TTFT (ms) | 461.27 [465.41, 461.27, 449.97] | 449.36 [449.36, 453.68, 448.02] | -2.6% (err max 2px vs 3px) |
| Vision 1080p fresh decode (tok/s) | 335.9 [335.9, 328.0, 356.2] | 352.7 [346.2, 352.7, 355.3] | +5.0% |
| KV pool / graph capture failures | 2,064,384 / 0 | 2,064,384 / 0 | Unchanged |
| Live `mf verify` (math/det/JSON/needle) | PASS (`a0dccbfdd7f3993f`) | PASS (`a0dccbfdd7f3993f`) | Exact math hash match; 79.8 -> 85.1 tok/s |

Notes: Long greedy outputs (`conv_t0`, `struct_t0`) exhibit non-bitwise BF16 accumulation wording differences (producing `600` vs `695` tokens on `struct_t0`, both valid JSON); exact math (`a0dccbfdd7f3993f`), tool-call JSON (`0822e8a43dff6642`), refusal (`False`), and 6/6 needle recall match stock. `Agent-Venus-35BA3B-Uncensored-NVFP4` also passed live `mf verify` (`kv_capacity_tokens=1,179,648`, `prefill_graph_capture_failures=0`, `needle=2/2`, `math=PASS`, `decode_tok_s=144.6`). A controlled follow-up on identical fixed `79,519–79,521`-token prompts (`cached=0`, cache cleared before each repeat, `1` spill/run, 3/3 identical output SHAs `ebe103a30d9dc57f`, `f9fc09535b12fabe`, `b9e8933205108bd4`, 3/3 needle hit) confirmed there is **no `64K` kernel regression**:

| Controlled Follow-Up Metric | Stock `55eaf18` median [3 samples] | Combined `3ce8d58` median [3 samples] | Median Change |
| --- | ---: | ---: | ---: |
| `79.5K` fixed prefill `pp` (tok/s) | 11458.6 [11478.7, 11458.6, 11450.8] | 11494.0 [11509.6, 11494.0, 11453.0] | +0.3% |
| `79.5K` fixed decode `tg` (tok/s) | 412.7 [402.9, 423.4, 412.7] | 419.7 [383.9, 419.7, 438.0] | +1.7% |
| `79.5K` fixed TTFT | — | — | -0.3% |

This indicates the earlier `-13.2%` reading at `97K–106K` varied prompts came from prompt-length spread and `44` disk spills. `B=4` `agg_e2e` variance (`-8.3%`) continues to reflect longest-tail output length spread (`13.3K–15.5K` vs `12.9K–13.8K` total output tokens).
