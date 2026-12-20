# Lumenfold

**Zero-Python C++20 / CUDA 20 universal elastic local inference engine — turning consumer and workstation GPUs (`sm_120a` Blackwell, `sm_90a` Hopper, `sm_89` Ada) into extreme-performance local compute workers for cloud SOTA orchestrators.**

English | [简体中文](README.zh-CN.md) · **Benchmarked Commit:** `4c5f48f` *(3-tier cache fixes verified through `171d83a`)*

- **Deep-dive docs:** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

![Cloud SOTA Orchestrator to Elastic Local GPU Worker](docs/assets/distributed-worker-pool.svg)

---

## 1. Why Lumenfold

Conventional local engines force a false trade-off: optimize for one chat stream while DDR5 and NVMe sit idle, or pre-slice VRAM into fixed concurrency slots that slash context ceilings and force restarts whenever traffic shifts between solo reasoning and multi-agent bursts.

Lumenfold unifies GPU VRAM, pinned host DDR5, and `O_DIRECT` NVMe into **one zero-floor elastic compute worker** steered by external cloud SOTA orchestrators (or interactive clients) over a physically isolated HTTP control plane:

1. **Zero-Preset Elastic CUDA VMM (`--max-num-seqs auto`, `floor_slots = 0`)**: Exposes **`128` virtual lanes** via CUDA Driver VMM (`cuMemMap`/`cuMemUnmap`) with zero idle per-slot VRAM lock-in. Scale seamlessly from solo `1M` reasoning to `C=32` bursts inside the same process — **zero restarts, zero preemptions**.
2. **Native `1M` Pure-VRAM Context (`--max-model-len auto`, `YaRN = OFF`)**: Clamps logical context to native **`1,048,576` tokens** (`yarn_enabled = false`, `rope_scaling_factor = 1.0`) over 64-token paged `NVFP4`/`FP8`/`INT8`/`BF16` KV pools — no per-lane slicing, no silent RoPE distortion.
3. **Solo Roofline + Multi-Batch Tensor-Core Throughput**: Pairs Blackwell `sm_120a` TMA Split-K `W4A16` window GEMMs (`T ∈ [2, 16]`) with native `W4A4` FP4×FP4 dispatch (`T >= 17`), `UniformPages` 64-key splits, confidence-gated Tree `DFlash-2`, and Blackwell PDL — **`330–872 tok/s`** solo and **`2,870 tok/s`** decode-window aggregate at `C=32` in the same process.
4. **3-Tier Prefix Cache & Session Fabric (`VRAM / DDR5 / NVMe`)**: Active kernels read L1 GPU VRAM only (64-token Radix tree, 2-hit promotion, SHA-256 chain keys). Named `session_id` states in VRAM are **never implicitly evicted**; orchestrators explicitly `park`/`thaw` across pinned DDR5 (`HostKvPool`) and `4 KiB`-aligned `O_DIRECT` NVMe (`FileKvStore`, `SGK2`, dual `xxHash64`) — or `DELETE` short sessions and recompute cold at **`15K–27K tok/s`**.
5. **Physical-Isolation Bitter-Lesson Control Plane (`--control-port`)**: Serves **11 `/v1/control/*` routes + `/health`** on a dedicated HTTP socket + 16-thread pool (`p95 = 0.68 ms` under peak chaos load). The engine owns exact physical telemetry (27 fields) and deterministic mechanisms; external orchestrators own 100% of policy.
6. **Universal Multi-Family, Multi-Protocol Binary**: Single zero-Python engine (`lumenfold-engine` + `liblumenfold.so`, plus `lumenfold-cli` and `lumenfold-embed`) compiling **15 generative model families** + **2 embedding models**, serving **OpenAI** (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/tokenize`), **Anthropic** (`/v1/messages`, `/v1/messages/count_tokens`), **Embeddings** (`/v1/embeddings`), **Vision** (`--offload-vision`, `--vision-fp8`, `VisionOutputCache`, singleflight), 7 tool-call parsers, thinking retention, and optional fused FP32 directional ablation.

![Lumenfold Universal Architecture](docs/assets/architecture.svg)

---

## 2. Universal Model Matrix (15 Generative Families + 2 Embedding Models)

All **15** `serve_t_*` families compile into one `lumenfold-engine` binary (`csrc/src/serve/targets/registry.cpp`) for both single-GPU and multi-GPU pipeline-parallel serving.

![All 15 Compiled Model Families](docs/assets/model-matrix.svg)

| # | Target Key | Representative Models | Structure | Vision | Speculative | Weight Profiles |
|---:|---|---|---|---|---|---|
| 1 | `muse_glimmer` | `Muse-Glimmer-1.5-30B` *(Flagship)* | 52L dense (39 SWA `2K` + 13 global), `1M` ctx, FP32 ablation | Yes (`--offload-vision`) | DFlash-2 (`5L`, `k<=15`) | `nvfp4-mixed`, `groupwise-int` |
| 2 | `qwen4exp` | `Qwen4-35B-A3B` *(Flagship)* | 40L MoE (30 GDN + 10 QSA), 256E top-8 + shared, 4-stream HC, PLE | Yes (`--vision-fp8`) | DFlash-2 (`5L`, `k<=7`) / MTP (`1L`) | `routed-nvfp4-hc-v1`, `w8-hc-v1` |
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
- **Quantization & Frontend**: `NVFP4`, `NVFP4_A16`, `MXFP4`, `MXFP8`, `FP8` (row/channel/128×128 block), `W8G32`, `Q4/Q5/Q6`, direct GGUF K/I-quants (`Q2_K`..`Q8_0`, `IQ1_S`..`IQ4_NL`); 7 tool parsers (`muse_glimmer`, `qwen3_coder`/`qwen3_xml`, `hermes`, `spark25`, `llama3_json`/`llama4_json`, `gemma4`), reasoning parsers (`qwen3`, `deepseek_r1`, `glm4_moe`, `think`), `llguidance`/`xgrammar` grammars, server-side SHA-256 thinking retention (`512 MiB` LRU / 6h TTL), LoRA hot-swap, `/sleep` & `/wake_up`.

---

## 3. Blackwell `sm_120a` Execution Stack

Requires **CUDA `>= 13.0`** (185 W8/NVFP4 kernels declare 49–97 KiB static shared memory). Commits `86e4f60 → bcd7a3c → 4c5f48f → 1450772 → 171d83a` ship:

- **TMA Split-K `nvfp4_window_gemm` (`T ∈ [2, 16]`)**: Fused gate+up+SwiGLU `W4A16` kernel with zero dynamic workspace; removes `cutlass3x`, activation quantize, and standalone `silu_and_mul` from solo/small-`T` decode.
- **Native `W4A4` Dispatch (`T >= 17`) & `B=2` Cold Fix**: Crosses over to FP4×FP4 Tensor Cores at `T >= 17` (`lm_head >= 64`) and initializes `AdaptiveDFlash` `B=2` at `min(7, max)` — eliminating the ~3 s cold `B=2` stall (`227.1 ms` p50 client TTFT).
- **Packed Tree GQA + Fused Sigmoid Gate + `UniformPages`**: Packs `B == 1` tree verify (`M=16`, `uint32_t` mask, temp `0.60`, lossless `SEQUOIA=0`) into one multi-lane launch, fuses sigmoid gating into GQA reduction, and clamps batched `FP8_E4M3FN` + `NVFP4` SWA waves (`+23%` to `+31%` at `C=16/32`).
- **Overlapped 5L `DFlash-2` KV Commit & `>= 48K M=8` Tree Scaling**: Side-stream KV overlap with explicit 1D `dflash_rope_positions` (Vision M-RoPE safe) and pre-egress `commit_done` fence (cancellation safe); auto-scales tree verify `M=16 → M=8` at `>= 48K` (`15.38 ms/r` at `48K` vs `15.72 ms/r` at `32K`).
- **Blackwell PDL & Fused Micro-Kernels**: `pdl::wait_for_dependencies()` / `trigger_dependents()` across core decode kernels, 1-pass `ablate+rmsnorm` (104 FP32 vectors), 4-warp `bf16_sliced_k`, parallel `dflash_walk (split=1)`, and persistent `nvfp4_head_topk`.

![Single-Round Decode Anatomy and >=48K M=8 Scaling](docs/assets/round-anatomy.svg)

---

## 4. Benchmark Methodology & Anti-Faking Disclosure

All Section 5 numbers were audited on a single **RTX 5090 (32,607 MiB)** at commit **`4c5f48f`** (with post-fix 3-tier cache verification through **`1450772 → 171d83a`**), `0` prior GPU processes, `0` CUDA/OOM errors, and `preempted = recomputed = growth_refusals = 0`:

1. **Dual-Source Verification**: Every result pairs independent client-side SSE timing with raw `lumenfold-engine` server logs (`decode`, `prefill`, `ttft`, `tpr`, `ms/round`, `cache`, `reuse`).
2. **Zero Cache Cheating**: Every cold run invokes `POST /v1/control/prefix-cache/clear {"tier": "all"}`; every request in concurrency batches uses a unique `~1K` Python excerpt and unique system prompt; **`cache=0` / `reuse=full_reset`** is confirmed on 100% of cold requests.
3. **Real Non-Repetitive Corpus**: `1K–172K` long-context points and `>113K` needles concatenate unique Python 3.12 stdlib `.py` modules (1–41 files) — zero synthetic filler.
4. **Strict Taxonomy & Distribution**: `conv`, `prose`, and `struct` (**200-object Structured JSON array**, never disguised as chat/coding) are separated and reported as **mean / median (`min–max`)** across `n=3` / `n=5` runs, with zero `k=0` headline inflation.
5. **Honest Hardware & Determinism Boundaries**:
   - **`Qwen4-35B-A3B` 32 GiB `1M` Envelope**: `21.19 GiB` weights leave `6.94 GiB` free (`1,179,648` idle `auto` KV tokens at `390 KiB`/page); full `1M` prefill + workspace + `512 MiB` headroom exceeds 32 GiB. Use DDR5/NVMe tiering or cap `--max-model-len` (`Muse-Glimmer-1.5` at `16.15 GiB` holds `2,883,584` KV tokens, `10.82 GiB` free).
   - **`FileKvStore` Non-Persistence**: L3 NVMe (`O_DIRECT`, `SGK2`, dual `xxHash64`) does **not** auto-hydrate the in-memory Radix tree across cold restarts.
   - **3-Tier Prefix Cache Bit-Exactness (`4c5f48f → 1450772 → 171d83a`)**:
     - **`Muse-Glimmer-1.5-30B`**: **PASS** — **4/4 bit-identical SHA-256 (`9d501ac1cdc0e3ff`)** across cold/VRAM/DDR5/NVMe on `4c5f48f` (DFlash-2 ON) and **6/6 bit-identical (`b3a76d7cac9a6bff`)** on `1450772`.
     - **`Qwen4-35B-A3B` (`qwen4exp`)**: **PASS (all state bugs fixed in `1450772 → 171d83a`)** — the `4c5f48f` audit caught a strict `T=0` 4/4 SHA-256 mismatch and isolated 3 C++ state bugs (single-lane `advance_prefill` QSA `indexer_tail` capture & stale `deferred_fold_columns` fixed in **`1450772`**; padded prefill-graph column count to `qsa_indexer_append` fixed in **`171d83a`**). On `171d83a` with **default `LUMENFOLD_PREFILL_GRAPH=1`** and decode CUDA graphs ON (`pt=3,253, T=0, TG=256`): `--spec off` passes **6/6 bit-identical (`56330b02f5375ae3`)** across `cold_1 == cold_2 == sess_cold == sess_vram == sess_host == sess_disk`; `--spec dflash --full-head-draft` with `LUMENFOLD_DFLASH_SOLO_ADAPTIVE=0` (Tree Verify ON) passes **6/6 bit-identical (`334ea7a5a985eac4`)**; with the default optimized shortlist (`LUMENFOLD_DFLASH_SOLO_ADAPTIVE=0`), `cold_1` warms the process-global shortlist and all **5/5** subsequent runs (`cold_2..sess_disk`) match **`25c637ef749ddb20`**. Under default `LUMENFOLD_DFLASH_SOLO_ADAPTIVE=1`, `SoloDraftPolicy` adapts solo verify width `k` from live GPU timing, shifting non-`--batch-invariant` BF16 tie-breaks across turns while reproducing identically across separate restarts — confirming **zero remaining KV / GDN / QSA / Prefill-Graph state bugs on either flagship model**. Use `--batch-invariant` (disables `--spec`/cache) for strict cross-batch greedy determinism.

---

## 5. RTX 5090 Verified Benchmarks (Commit `4c5f48f`)

Unified launch flags: `--vision --offload-vision --max-num-seqs auto --max-model-len auto --kv-capacity auto --elastic-kv --kv-admission ondemand --kv-cache-dtype nvfp4 --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 --spec dflash --spec-adaptive --control-port 5095` (`Glimmer`: `--draft-tokens 15`, 104 ablation ON; `Qwen4`: `--vision-fp8 --draft-tokens 7`).

![RTX 5090 Dual-Flagship Benchmark Comparison](docs/assets/dual-model-5090.svg)

### 5.1 Single-Stream Basalt Fixtures (`cache=0` Before Every Run)

| Model | Fixture & Regime | `n` | In / Gen | Server Mean / Med (`Min–Max`) tok/s | Client Med | `tpr` | `ms/r` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Glimmer-1.5** | `conv` (`T=0.0`, `low`) | 3 | `175` / `512` | **301.80** / **302.8** (`297.8–304.8`) | 293.4 | 4.33 | 14.35 |
| **Glimmer-1.5** | `conv` (`T=0.0`, `xhigh`) | 3 | `175` / `512` | **330.10** / **330.4** (`327.8–332.1`) | 318.7 | 4.65 | 14.09 |
| **Glimmer-1.5** | `conv` (`T=0.6, p=0.95, k=20`, `low`) | 5 | `175` / `512` | **292.48** / **283.8** (`261.2–333.2`) | 273.8 | 4.17 | 14.25 |
| **Glimmer-1.5** | `conv` (`T=1.0, p=0.95, k=64`, `xhigh`) | 5 | `175` / `512` | **258.60** / **259.3** (`226.2–283.1`) | 250.6 | 3.67 | 14.18 |
| **Glimmer-1.5** | `prose` (`T=0.0`, `low`) | 3 | `159` / `512` | **212.87** / **212.9** (`212.0–213.7`) | 205.8 | 3.02 | 14.19 |
| **Glimmer-1.5** | `prose` (`T=0.0`, `xhigh`) | 3 | `159` / `512` | **231.83** / **231.7** (`231.2–232.6`) | 223.4 | 3.31 | 14.28 |
| **Glimmer-1.5** | `prose` (`T=0.6, p=0.95, k=20`, `low`) | 5 | `159` / `512` | **211.12** / **206.4** (`193.2–228.1`) | 199.5 | 3.00 | 14.21 |
| **Glimmer-1.5** | `prose` (`T=1.0, p=0.95, k=64`, `xhigh`) | 5 | `159` / `512` | **203.70** / **197.5** (`195.0–222.9`) | 190.9 | 2.89 | 14.17 |
| **Glimmer-1.5** | **`struct` (JSON 200-obj)** (`T=0.0`, `low`) | 3 | `234` / `1024` | **872.30** / **874.1** (`866.8–876.0`) | 851.2 | 12.48 | 14.31 |
| **Qwen4-35B** | `conv` (`T=0.0`) | 3 | `48` / `512` | **324.73** / **327.0** (`313.5–333.7`) | 304.3 | 3.64 | 11.20 |
| **Qwen4-35B** | `conv` (`T=0.6, p=0.95, k=20`) | 3 | `48` / `512` | **297.80** / **296.1** (`274.3–323.0`) | 274.7 | 3.30 | 11.08 |
| **Qwen4-35B** | `prose` (`T=0.6, p=0.95, k=20`) | 3 | `29` / `512` | **266.77** / **269.6** (`258.9–271.8`) | 250.3 | 2.88 | 10.80 |
| **Qwen4-35B** | **`struct` (JSON 200-obj)** (`T=0.0`) | 3 | `108` / `1024` | **658.93** / **659.4** (`657.9–659.5`) | 613.6 | 7.41 | 11.25 |
| **Qwen4-35B** | Vision `256×256` PNG (`T=0.0`, `--vision-fp8`) | 2 | `116` / `256` | **362.35** / **362.35** (`344.6–380.1`) | 336.0 | 3.84 | 10.59 |

*Qwen4 standalone Vision client TTFT med: **`68.4 ms`** (`0` idle ViT VRAM).*

### 5.2 Real Python 3.12 Long-Context (`1K–172K`) & `>113K` Needles (`T=0.0`, `cache=0`, `YaRN=OFF`)

![Long-Context Cold Prefill and Decode Curve](docs/assets/prefill-curve.svg)

| Point | Prompt Tok | `.py` Files | Client / Server TTFT | Client / Server PP | Client / Server TG | `tpr` | `ms/r` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Glimmer `1K` | `1,057` | 1 | `187.4` / `171 ms` | `5,641.5` / `8,546.6` | `306.8` / **310.1** | 4.88 | 15.74 |
| Glimmer `4K` | `3,971` | 3 | `376.6` / `352 ms` | `10,543.9` / `13,166.1` | `255.4` / **257.0** | 4.20 | 16.34 |
| Glimmer `8K` | `7,502` | 2 | `572.6` / `551 ms` | `13,101.0` / `15,034.4` | `235.3` / **238.3** | 3.74 | 15.70 |
| Glimmer `16K` | `17,641` | 1 | `1,187.6` / `1,165 ms` | `14,854.6` / **15,941.5** | `226.9` / **229.1** | 3.74 | 16.33 |
| Glimmer `32K` | `40,901` | 6 | `2,978.7` / `2,956 ms` | `13,731.1` / `14,260.4` | `221.1` / **224.6** | 3.53 | 15.72 |
| Glimmer `48K` *(M=8)* | `55,272` | 7 | `4,355.6` / `4,331 ms` | `12,689.9` / `13,059.0` | `240.4` / **243.2** | 3.74 | **15.38** |
| Glimmer `64K` | `58,612` | 7 | `4,723.7` / `4,699 ms` | `12,408.2` / `12,757.8` | `199.0` / **202.3** | 3.23 | 15.97 |
| Glimmer `128K` | `115,368` | 24 | `11,954.7` / `11,924 ms` | `9,650.4` / `9,799.9` | `172.5` / **175.6** | 3.02 | 17.20 |
| Glimmer `172K` | `160,780` | 41 | `19,434.1` / `19,401 ms` | `8,273.1` / `8,377.0` | `182.5` / **185.8** | 3.41 | 18.35 |
| **Glimmer `131K` Needle** | **`138,659`** | depth `0.50` | `15,582.8` / `15,552 ms` | `8,898.2` / **9,018.3** | `336.9` / **334.8** | 5.79 | 17.29 |
| **Qwen4 `113K` Needle** | **`113,515`** | depth `0.50` | `4,297.4` / `4,290 ms` | `26,414.8` / **27,023.3** | `321.9` / **337.7** | 2.85 | 8.44 |

*Both passkeys (`GLIMMER-4C5F48F-NEEDLE-847291`, `QWEN4-4C5F48F-NEEDLE-639154`) passed verbatim in `content` (`cache=0`).*

### 5.3 Zero-Restart Elastic Concurrency (`--max-num-seqs auto`, `T=1.0`, `gen=256`, `cache=0`)

Unique `~1K` Python prompts + unique system prompts per request (`100% cache=0`, `preempted=0`). Reports both **Agg E2E TG** (`total_gen / wall`, including `~16K/32K` cold prefill) and **Decode-Win Agg TG** (`total_gen / (wall - ttft_med)`).

![Zero-Restart Elastic Concurrency Scaling](docs/assets/concurrent-throughput.svg)

| Model | `C` | Wall (s) | Gen | Agg E2E TG | Decode-Win Agg TG | Server Req Med | Client TTFT p50 / p95 (ms) | TPOT (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Glimmer-1.5** (`xhigh`) | 1 | 1.022 | 256 | 250.51 | 301.84 | 307.80 | 173.9 / 173.9 | 3.32 |
| **Glimmer-1.5** (`xhigh`) | **2** *(cold)* | 1.782 | 512 | 287.27 | 329.28 | 243.35 | **227.1 / 237.1** | 4.60 |
| **Glimmer-1.5** (`xhigh`) | 4 | 1.716 | 1,024 | 596.79 | 770.97 | 384.10 | 387.8 / 423.1 | 3.02 |
| **Glimmer-1.5** (`xhigh`) | 8 | 2.207 | 2,048 | 927.79 | 1,377.99 | 205.10 | 720.8 / 742.6 | 5.00 |
| **Glimmer-1.5** (`xhigh`) | 16 | 4.180 | 4,096 | 980.00 | 2,007.05 | **166.95** | 2,139.2 / 2,141.8 | 6.65 |
| **Glimmer-1.5** (`xhigh`) | 32 | 6.390 | 8,192 | 1,281.96 | **2,869.96** | **160.90** | 3,535.6 / 3,586.6 | 7.74 |
| **Qwen4-35B** | 1 | 0.995 | 256 | 257.39 | 280.39 | 299.80 | 81.6 / 81.6 | 3.57 |
| **Qwen4-35B** | 4 | 1.394 | 1,024 | 734.78 | 863.94 | 256.80 | 208.3 / 246.3 | 4.01 |
| **Qwen4-35B** | 8 | 2.182 | 2,048 | 938.60 | 1,133.05 | 162.10 | 374.5 / 400.0 | 6.37 |
| **Qwen4-35B** | 16 | 3.206 | 4,096 | **1,277.59** | **1,776.80** | 137.40 | 900.8 / 953.4 | 7.76 |

*`Glimmer-1.5` greedy unique Python batches (`T=0.0, low, gen=256, cache=0`, `B=1/2/4/8`): Agg E2E `252.78 / 385.44 / 522.93 / 764.24` (`289.56 / 483.76 / 638.75 / 1,084.17` Decode-Win), `0` preemptions.*

### 5.4 Chaos Mix, Dynamic Regime Shift & 3-Tier Cache Audit

![Production Resilience Audit: Chaos Mix, 3-Tier Cache and Dynamic Regime Shift](docs/assets/multi-tenant-dogfood.svg)

- **Chaos Mix (`Glimmer-1.5`, wall `23.576 s`, `/v1/control/qos` active)**: **`10/10`** HTTP 200 (`1× 145,250t` needle **`PASS`** [`7,992.8` PP / `219.5` TG] + `6×` `T=1.0` chats + `2×` `256×256` PNG vision + `1×` VIP `priority=100`); **`3/3`** mid-flight cancellations (`DELETE /v1/control/requests/{id}?park=none` → `finish=cancelled` in `0.44–0.66 s`); VIP TTFT **`136.74 ms`** client (**`121 ms`** server), **`271.4 tok/s`** decode; isolated `:5095` poll **`p95 = 0.68 ms`**.
- **Dynamic Regime Shift (Zero Restart)**: `struct` `875.5` → `prose T=1.0 xhigh` `207.7` → `C=16` burst `1,071.68` E2E (`177.9` req med, `0` preempt) → `struct` **`882.1 tok/s` (`100.75%` recovery)**.
- **3-Tier Prefix Cache (`T=0.0`, `TG=128`)**:

| Model & Tier | Tokens / `cache` | Park / Thaw | Client / Server TTFT | Server Decode | Bit-Exactness Status |
|---|---:|---:|---:|---:|---|
| **Glimmer-1.5** (`4c5f48f`) Cold → L1 VRAM | `4,425` / `0→4,425` | — | `395.3/374` → **`30.0/9 ms`** | `277.6` / `277.6` | **4/4 BIT-EXACT PASS** (`9d501ac1cdc0e3ff`) |
| **Glimmer-1.5** (`4c5f48f`) L2 DDR5 / L3 NVMe | `4,425` / `4,425` | L2 `8.7`/`5.9` · L3 `2.2`/`136.5 ms` | **`28.4/7`** · **`27.8/7 ms`** | `283.6` / `281.9` | **4/4 BIT-EXACT PASS** (`host/disk_restores += 1`) |
| **Qwen4-35B** (`4c5f48f`, DFlash ON) Cold→L1/L2/L3 | `3,498` / `3,498` | L2 `3.9`/`6.4` · L3 `31.3`/`85.5 ms` | `184.8` → **`6.3/6 ms`** | `315–355` | `4c5f48f` 4/4 SHA-256 `FAIL` (`BUG-1/2/3` fixed in `1450772→171d83a`) |
| **Qwen4-35B** (`1450772`, `PREFILL_GRAPH=0`, `--spec off`) | `3,498` / `3,498` | L2 `2.21`/`5.91` · L3 `2.18`/`55.02 ms` | `170` → **`6.4 ms`** | `264–265` | **6/6 BIT-EXACT PASS** (`28579c788f105763`) |
| **Qwen4-35B** (`171d83a`, default `PREFILL_GRAPH=1`, `TG=256`) | `3,253` / `3,253` | Cold / VRAM / Host / Disk | Default graphs ON | — | **6/6 PASS** `--spec off` (`56330b02f5375ae3`) & DFlash `--full-head-draft` `SOLO_ADAPTIVE=0` (`334ea7a5a985eac4`); **5/5 PASS** shortlist post-warmup (`25c637ef749ddb20`) |

*`1450772` `Glimmer-1.5` non-regression: `conv T=0 low` `298.6/306.1`, `xhigh` `328.7/327.6`, `struct` `861.9/871.0`, **6/6 bit-identical** 3-tier cache (`3,629t`, `b3a76d7cac9a6bff`).*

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
# Build (use "89;90a;120a" for multi-arch; add sinfer / lumenfold-embed as needed)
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

```bash
# Serve (for Qwen4-35B-A3B, add --vision-fp8 and set --draft-tokens 7)
./build/lumenfold-engine /path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4.lumenfold \
  --served-model-name Muse-Glimmer-1.5-30B-Uncensored-NVFP4 \
  --host 127.0.0.1 --port 5094 --control-port 5095 \
  --vision --offload-vision --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv \
  --kv-admission ondemand --max-model-len auto --max-num-seqs auto \
  --spec dflash --draft-tokens 15 --spec-adaptive \
  --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 \
  --prefix-cache-disk-dir /var/cache/lumenfold/kv_disk \
  --max-pending-requests 128 --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer --thinking-retention all

# OpenAI / Anthropic inference (:5094) + isolated control plane (:5095)
curl -sS http://127.0.0.1:5094/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5-30B-Uncensored-NVFP4","priority":100,"session_id":"planner-42","max_tokens":512,"messages":[{"role":"user","content":"Compare B-trees and LSM trees."}]}'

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
| `--kv-cache-dtype`, `--spec`, `--draft-tokens`, `--spec-adaptive` | `auto` / off | `nvfp4`/`fp8`/`int8`/`bf16` KV; `dflash`/`mtp` + adaptive controller |
| `--ablation-file`, `--ablation-scale`, `--no-ablation` | bundled `1.0` | FP32 directional ablation (1-pass fused, isolated in prefix cache keys) |
| `--vision`, `--offload-vision`, `--vision-fp8` | off | C++ vision tower, zero-idle ViT offload, `MXFP8` vision projections |
| `--enable-prefix-caching`, `--prefix-cache-{host,disk}-gb` | off | L1 VRAM Radix + L2 pinned DDR5 + L3 `O_DIRECT` `xxHash64` NVMe |
| `LUMENFOLD_NVFP4_WINDOW_GEMM` / `LUMENFOLD_NVFP4_A16_W4A4_MIN_T` | `1` / `17` | TMA Split-K (`T <= 16`) & native `W4A4` FP4×FP4 crossover |
| `LUMENFOLD_NVFP4_UNIFORM_SPLITS` / `LUMENFOLD_NVFP4_FUSE_GATE` | `1` / `1` | 64-key `UniformPages` (+ FP8 SWA clamp) & fused sigmoid output gate |
| `LUMENFOLD_TREE_PACKED_ATTN` / `LUMENFOLD_DFLASH_OVERLAP_NVFP4` | `1` / `1` | Packed multi-lane tree GQA & overlapped 5L `DFlash-2` KV commit |
| `LUMENFOLD_DFLASH_TREE_LONG_CTX_THRESHOLD` / `*_MAX_NODES` | `49152` / `8` | Dynamic `>= 48K` tree verify scaling (`M=16 → M=8`) |
| `LUMENFOLD_DFLASH_TREE_SCALE` / `LUMENFOLD_DFLASH_TREE_SEQUOIA` | `0.60` / `0` | Best-First tree temperature & lossless direct target draw |

- **Operational Notes**: `Muse-Glimmer-1.5` conversion expects ModelOpt `MIXED_PRECISION` safetensors (`NVFP4` MLPs + `W4A16_NVFP4` attn/head); under WSL2, oversized host/media budgets can hit Windows page-locked limits; `qwen4exp` carries ~50+ MiB BF16 GDN state per session (prefer `DELETE` + cold recompute for `< 2K` idle sessions).
- **Suites**: [`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) · [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) · [`bench/dogfood_suite.py`](bench/dogfood_suite.py) · [`bench/soak_suite.py`](bench/soak_suite.py).

---

## 9. License & Upstream Attribution

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating Apache-2.0 extensions adapted from [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all), MIT kernels/utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE).
