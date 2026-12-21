# Lumenfold

**Zero-Python C++20 / CUDA 20 universal elastic local inference engine — turning consumer and workstation GPUs (`sm_120a` Blackwell, `sm_90a` Hopper, `sm_89` Ada) into extreme-performance local compute workers for cloud SOTA orchestrators.**

English | [简体中文](README.zh-CN.md) · **Benchmarked Commit:** `65873c5` *(dual-model audit `PASS`, build `1bf5c39d`)*

- **Deep-dive docs:** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

![Cloud SOTA Orchestrator to Elastic Local GPU Worker](docs/assets/distributed-worker-pool.svg)

---

## 1. Why Lumenfold

Conventional local engines force a false trade-off: optimize for one chat stream while DDR5 and NVMe sit idle, or pre-slice VRAM into fixed concurrency slots that slash context ceilings and force restarts whenever traffic shifts between solo reasoning and multi-agent bursts.

Lumenfold unifies GPU VRAM, pinned host DDR5, and `O_DIRECT` NVMe into **one zero-floor elastic compute worker** steered by external cloud SOTA orchestrators (or interactive clients) over a physically isolated HTTP control plane:

1. **Zero-Preset Elastic CUDA VMM (`--max-num-seqs auto`, `floor_slots = 0`)**: Exposes **`128` virtual lanes** via CUDA Driver VMM (`cuMemMap`/`cuMemUnmap`) with zero idle per-slot VRAM lock-in (`mapped_slot_vram_bytes = 0` verified at idle). Scale seamlessly from solo `1M` reasoning to `C=16/32` bursts inside the same process — **zero restarts, zero preemptions**.
2. **Native `1M` Pure-VRAM Context (`--max-model-len auto`, `YaRN = OFF`)**: Clamps logical context to native **`1,048,576` tokens** (`yarn_enabled = false`, `rope_scaling_factor = 1.0`) over 64-token paged `NVFP4`/`FP8`/`INT8`/`BF16` KV pools — no per-lane slicing, no silent RoPE distortion.
3. **Solo Roofline + Multi-Batch Tensor-Core Throughput**: Pairs Blackwell `sm_120a` TMA Split-K `W4A16` window GEMMs (`T ∈ [2, 16]`) with native `W4A4` FP4×FP4 dispatch (`T >= 17`), `UniformPages` 64-key splits, deep-spine Tree `DFlash-2` + conservative `SuffixAutomaton` drafter skip, and incumbent `b=2` precapture — delivering **`293–312 tok/s`** daily chat, **`1,018.3 tok/s`** structured JSON (`1,058.2 tok/s` verbatim copy), **`482.3 tok/s`** cold first-run `B=2`, and **`1,232.3 tok/s`** warm `B=8` in the same live process.
4. **3-Tier Prefix Cache & Session Fabric (`VRAM / DDR5 / NVMe`)**: Active kernels read L1 GPU VRAM only (64-token Radix tree, 2-hit promotion, SHA-256 chain keys). Named `session_id` states in VRAM are **never implicitly evicted**; orchestrators explicitly `park`/`thaw` across pinned DDR5 (`HostKvPool`) and `4 KiB`-aligned `O_DIRECT` NVMe (`FileKvStore`, `SGK2`, dual `xxHash64`) — or `DELETE` short sessions and recompute cold at **`15K–27K tok/s`**.
5. **Physical-Isolation Bitter-Lesson Control Plane (`--control-port`)**: Serves **11 `/v1/control/*` routes + `/health`** on a dedicated HTTP socket + 16-thread pool (`p95 = 0.52 ms` under peak chaos load). The engine owns exact physical telemetry (27 fields) and deterministic mechanisms; external orchestrators own 100% of policy.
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

Requires **CUDA `>= 13.0`** (185 W8/NVFP4 kernels declare 49–97 KiB static shared memory). Through commits `86e4f60 → bcd7a3c → 4c5f48f → 1450772 → 171d83a → 65873c5`, Lumenfold ships:

- **Incumbent `b=2` Precapture & `tuned_algos`-Before-Heuristic (`65873c5`)**: Precaptures default `b=2` short-context CUDA graphs (`0` idle `mapped_slot_vram_bytes`, `0` runtime lazy captures), checks `tuned_algos` before cuBLASLt heuristics, and prewarms `DFlash` `FusedProjEntry` + `bt=32` NVFP4/BF16 shapes — lifting cold first-run `B=2` **`104.2 → 482.3 tok/s`** (`0.827 s`, `14.43 ms/r`, **`+363%`**, beating `9096657` `405.6` even cold) and warm `B=8` to **`1,232.3 tok/s`** (`+16.4%` vs `171d83a`).
- **Deep-Spine `high_conf_chain` Tree + Conservative `SuffixAutomaton` Drafter Skip (`65873c5`)**: Extends `DFlash-2` tree verification with deep-spine `high_conf_chain` (`expected_spine >= 6.5 || mean_p >= 0.86`, `edge_scale = 0.60`), pushing Structured JSON (`struct`) to **`1,018.3 tok/s`** (`14.83 tpr / 92.4%`, beating `Basalt int8` `999`), paired with conservative verbatim `SuffixAutomaton` drafter skip (`match >= 20`, per-lane reset) lifting Verbatim Long-Copy to **`1,058.2 tok/s`** (`+10.7%`, `13.05 ms/r`, **4/4 SHA-256 bit-exact**).
- **Dense Global-KV `>= 48K` 5-Arm `SoloCond` & 1-Wave Batched GQA Clamp (`65873c5`)**: Routes dense global-KV solo rounds at `>= 48K` to 5-arm `SoloCond` (keeping unlimited `M=8` tree on QSA/GDN) while clamping `B > 1` batched GQA decode to 1 wave (`LUMENFOLD_ATTN_BATCH_WAVES=1`) — lifting `101K` to **`192.5`** (`+15.4%`), `138K` to **`178.4`** (`+8.8%`), and true `172K` (`172,328t`) to **`181.9 tok/s`** (`+31.7%` vs `171d83a` `138.1`) with bit-exact `<48K ↔ >=48K` switchback.
- **`directional_ablate` Occupancy (`REG: 85→48`), Fused `out_mult + logit_softcap`, BF16 Local Ring & VRAM Codebooks (`65873c5`)**: `__launch_bounds__(512, 2)` trims `directional_ablate` registers **`85 → 48`** (`0` spills, `2 CTAs/SM`); fuses `out_mult + logit_softcap` directly inside `nvfp4_sliced_k`; keeps the `DFlash-2` cyclic local KV ring in `BF16`; moves `DFlash-2` selector codebooks into GPU VRAM with manifest-aware headroom.
- **Core `sm_120a` Pipeline**: TMA Split-K `nvfp4_window_gemm` (`T ∈ [2, 16]`), native `W4A4` FP4×FP4 crossover (`T >= 17`, `lm_head >= 64`), `UniformPages` 64-key splits + fused sigmoid output gate, overlapped 5L `DFlash-2` KV commit (Vision M-RoPE & `commit_done` cancellation safe), Blackwell PDL, 4-warp `bf16_sliced_k`, and persistent `nvfp4_head_topk`.

![Single-Round Decode Anatomy and >=48K Scaling](docs/assets/round-anatomy.svg)

---

## 4. Benchmark Methodology & Anti-Faking Disclosure

All Section 5 numbers come verbatim from our same-session dual-model audit on a single **RTX 5090 (32,607 MiB)** comparing commit **`65873c5`** (`liblumenfold.so` `1bf5c39d`) against untouched **`OLD 171d83a`**, **`9096657`**, and **`Basalt int8`**, with `/proc/$PID/maps` library verification across all 7 candidate launches, `0` prior GPU apps, `0` CUDA/OOM/segfault errors, `0` lazy graph captures, `preempted = recomputed = growth_refusals = 0`, and idle `mapped_slot_vram_bytes = 0` on both models:

1. **Dual-Source Ground Truth**: Every result pairs independent client-side SSE timing with raw `lumenfold-engine` server logs (`decode`, `prefill`, `ttft`, `tpr`, `ms/round`, `cache`, `reuse`).
2. **Zero Cache Cheating**: Every cold run invokes `POST /v1/control/prefix-cache/clear {"tier": "all"}`; every request in concurrency batches carries a unique Python excerpt and unique system prompt; **`cache=0` / `reuse=full_reset`** is asserted on 100% of cold requests.
3. **Real Non-Repetitive Corpus**: The `1K–172K` context ladder and `>114K` needles concatenate unique Python 3.12 stdlib `.py` modules — zero synthetic filler.
4. **Strict Workload Taxonomy & Spread**: Daily chat (`conv` `293.3`, `conv T=0.6` `275.9`, `prose T=0.6` `202.1`), **Structured JSON (200-object array)** (`struct` `1,018.3`), and **Verbatim Long-Copy** (`verbatim_copy` `1,058.2`) are strictly separated — never conflated — and reported as **mean / median (`min–max`)** across repeated runs with zero `k=0` headline inflation.
5. **Honest Boundaries & Non-Blocking Caveats**:
   - **`Qwen4-35B-A3B` 32 GiB `1M` Envelope**: `21.19 GiB` weights leave `6.94 GiB` free (`1,179,648` idle `auto` KV tokens at `390 KiB`/page); full `1M` prefill + workspace + `512 MiB` headroom exceeds 32 GiB. Use DDR5/NVMe tiering or cap `--max-model-len` (`Muse-Glimmer-1.5` at `16.15 GiB` holds `2,883,584` KV tokens, `10.82 GiB` free).
   - **`FileKvStore` Non-Persistence**: L3 NVMe (`O_DIRECT`, `SGK2`, dual `xxHash64`) does **not** auto-hydrate the in-memory Radix tree across cold restarts.
   - **Glimmer Startup Load Trade-Off**: One-time startup load is `27.45 s` (run 1) / `21.97 s` (run 2) vs `15.94 s` on `OLD 171d83a` (`+6–11 s`) to precapture `b=2` CUDA graphs (`mapped_slot_vram_bytes = 0` at idle, `0` runtime lazy captures). Qwen4 default DFlash startup sped up `33.40 s → 27.10 s` (`-18.9%`).
   - **3-Tier Prefix Cache Bit-Exactness (`65873c5`, `PREFILL_GRAPH=1` default)**:
     - **`Muse-Glimmer-1.5-30B`**: **6/6 BIT-EXACT PASS (`b037af019755fecd`)** across `cold_1 == cold_2 == sess_cold == sess_vram == sess_host == sess_disk` with `DFlash-2` + `SuffixAutomaton` ON, plus **4/4 SHA-256 bit-exact** `LUMENFOLD_SUFFIX_SPEC=1 vs 0` (`struct`, `conv`, `py1k`, `verbatim_copy`).
     - **`Qwen4-35B-A3B` (`qwen4exp`)**: Core `--spec off` (`PREFILL_GRAPH=1`) passes **6/6 BIT-EXACT (`3419cfeff40a7580`)**, and **VRAM == DDR5 == NVMe** park/thaw serialization is **3/3 BIT-EXACT across ALL 4 Qwen4 modes** (`B1`, `B3-default`, `B3-fullhead`, `B4`) — zero state corruption. Pre-existing non-`--batch-invariant` DFlash caveat: without `--batch-invariant`, Qwen4 DFlash splits between cold prefill and `restore_turn_checkpoint` (`B3-fullhead`: cold 3/3 `23334f7a` [`3.34 tpr`] vs restore 3/3 `51702623` [`3.26 tpr`]; `ShortlistCtxRing`/`--spec-adaptive` also drifts run-to-run on `T=0`, identical to `OLD 171d83a`). Use `--batch-invariant` (disables `--spec`/cache) for strict cross-batch greedy determinism.

---

## 5. RTX 5090 Verified Benchmarks (Commit `65873c5`)

Unified launch flags: `--vision --offload-vision --max-num-seqs auto --max-model-len auto --kv-capacity auto --elastic-kv --kv-admission ondemand --kv-cache-dtype nvfp4 --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 --spec dflash --spec-adaptive --control-port 5095` (`Glimmer`: `--draft-tokens 15`, 104 ablation ON; `Qwen4`: `--vision-fp8 --draft-tokens 7`, `LUMENFOLD_QWEN4_DFLASH_TAP=next`).

![RTX 5090 Dual-Flagship Benchmark Comparison](docs/assets/dual-model-5090.svg)

### 5.1 Single-Stream Basalt Fixtures & Verbatim Long-Copy (`cache=0` Before Every Run)

| Model | Fixture & Regime *(Strict Label)* | `n` | In / Gen | `65873c5` Mean / Med (`Min–Max`) tok/s | Client Med | `tpr` | `ms/r` | vs Same-Session `OLD 171d83a` / `Basalt` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Glimmer-1.5** | `conv` (`T=0.0`, `low`) | 3 | `175` / `512` | **293.27** / **293.1** (`293.0–293.7`) | 283.4 | 4.22 | **14.39** | **`+4.8%`** vs `OLD` `279.85` (`-0.69 ms/r`) |
| **Glimmer-1.5** | `conv` (`T=0.0`, `xhigh`) | 3 | `175` / `512` | **256.40** / **256.4** (`256.3–256.5`) | 248.1 | 3.72 | 14.51 | — |
| **Glimmer-1.5** | `conv` (`T=0.6, p=0.95, k=20`, `low`) | 5 | `175` / `512` | **275.92** / **274.0** (`260.8–292.2`) | 265.1 | 4.00 | **14.50** | **`+4.1%`** vs `OLD` `264.93` (`Basalt 292`) |
| **Glimmer-1.5** | `conv` (`T=1.0, p=0.95, k=64`, `xhigh`) | 5 | `175` / `512` | **252.36** / **253.1** (`232.8–264.5`) | 245.8 | 3.68 | 14.57 | — |
| **Glimmer-1.5** | `prose` (`T=0.0`, `low`) | 3 | `159` / `512` | **269.03** / **268.8** (`268.7–269.6`) | 260.2 | 3.84 | **14.27** | — |
| **Glimmer-1.5** | `prose` (`T=0.0`, `xhigh`) | 3 | `159` / `512` | **226.00** / **226.0** (`225.9–226.1`) | 218.3 | 3.29 | 14.56 | — |
| **Glimmer-1.5** | `prose` (`T=0.6, p=0.95, k=20`, `low`) | 5 | `159` / `512` | **202.08** / **204.7** (`192.4–208.5`) | 197.6 | 2.93 | 14.50 | Beats `Basalt int8` (`199`) |
| **Glimmer-1.5** | `prose` (`T=1.0, p=0.95, k=64`, `xhigh`) | 5 | `159` / `512` | **203.78** / **203.1** (`198.1–210.6`) | 196.1 | 2.95 | 14.50 | — |
| **Glimmer-1.5** | **`struct` (Structured JSON, 200-obj)** (`T=0.0`, `low`) | 3 | `234` / `1024` | **1,018.30** / **1,019.7** (`1,012.9–1,022.3`) | 992.3 | **14.83** | **14.56** | **`+7.4%`** vs `OLD` `948.15`; beats `Basalt 999` |
| **Glimmer-1.5** | **`verbatim_copy` (Verbatim Long-Copy)** (`T=0.0`) | 2 | `713` / `512` | **1,058.20** / **1,058.2** (`1,049.2–1,067.2`) | 1,042.2 | 13.81 | **13.05** | **`+10.7%`** vs `SUFFIX=0` (`956.0`, bit-exact) |
| **Qwen4-35B** | `conv` (`T=0.0`) | 3 | `48` / `512` | **311.67** / **321.3** (`281.5–332.2`) | 299.3 | 3.52 | **11.33** | **`+15.2%`** mean / **`+18.7%`** med vs `OLD 270.65` |
| **Qwen4-35B** | `conv` (`T=0.6, p=0.95, k=20`) | 3 | `48` / `512` | **309.17** / **308.8** (`307.0–311.7`) | 287.5 | 3.44 | **11.14** | — |
| **Qwen4-35B** | `prose` (`T=0.0`) | 3 | `29` / `512` | **262.47** / **262.6** (`247.6–277.2`) | 244.4 | 2.85 | **10.87** | — |
| **Qwen4-35B** | **`struct` (Structured JSON, 200-obj)** (`T=0.0`) | 3 | `108` / `1024` | **607.77** / **601.9** (`599.9–621.5`) | 561.3 | 7.06 | 11.61 | `SUFFIX=0`: `636.7` (`7.31 tpr`, `11.48 ms/r`) |

*Glimmer `struct` reached `92.4%` draft acceptance (`14.83 tpr`); `LUMENFOLD_SUFFIX_SPEC=0` gave `1,039.25 tok/s` (`14.27 ms/r`, SHA-256 `a1b1718e5f70` 100% bit-exact).*

### 5.2 Real Python 3.12 Context Ladder (`1K–172K`), `<48K` Switchback & `>114K` Needles (`T=0.0`, `cache=0`, `YaRN=OFF`)

![Long-Context Cold Prefill and Decode Curve](docs/assets/prefill-curve.svg)

| Point & Regime | Actual Tok | Client / Server TTFT | Server PP (tok/s) | Client / Server TG | `tpr` (`acc%`) | `ms/r` | vs `OLD 171d83a` / Ref |
|---|---:|---:|---:|---:|---:|---:|---|
| Glimmer `1K` (`PackedTree <48K`) | `1,057` | `183.6` / `162 ms` | `9,222.1` | `309.1` / **309.2** | 4.85 (27.2%) | 15.69 | — |
| Glimmer `4K` (`PackedTree <48K`) | `3,412` | `333.1` / `309 ms` | `13,008.6` | `311.3` / **310.9** | 4.88 (26.9%) | 15.70 | `+45.9%` vs `171d83a` hist `213.1` |
| Glimmer `8K` (`PackedTree <48K`) | `7,826` | `581.1` / `555 ms` | **15,470.0** | `239.9` / **241.0** | 3.97 (21.0%) | 16.47 | — |
| Glimmer `16K` (`PackedTree <48K`) | `17,082` | `1,199.4` / `1,167 ms` | `15,407.4` | `261.9` / **258.2** | 4.38 (24.6%) | 16.96 | `+27.7%` vs `171d83a` hist `202.2` |
| Glimmer `32K` (`PackedTree <48K`) | `31,608` | `2,289.7` / `2,257 ms` | `14,483.4` | `225.7` / **224.1** | 4.06 (21.7%) | 18.12 | `+18.8%` vs `171d83a` hist `188.7` |
| Glimmer `48K` (`PackedTree <48K`) | `37,624` | `2,863.2` / `2,786 ms` | `13,939.5` | `166.0` / **158.9** | 2.47 (29.0%) | 15.54 | — |
| Glimmer `64K` (`Boundary ~48K`) | `48,889` | `3,824.9` / `3,797 ms` | `13,191.1` | `194.8` / **197.6** | 2.95 (38.0%) | **14.93** | — |
| Glimmer `128K` (`SoloCond >=48K`) | `100,957` | `10,078.5` / `10,001 ms` | `10,244.4` | `204.3` / **192.5** | 3.26 (49.2%) | **16.94** | **`+15.4%`** vs `OLD 166.8` (byte-exact prompt) |
| Glimmer `172K` (`SoloCond >=48K`) | `137,585` | `15,853.8` / `15,775 ms` | `8,818.6` | `188.2` / **178.4** | 3.17 (46.3%) | **17.77** | **`+8.8%`** vs `OLD 163.9` (byte-exact prompt) |
| Glimmer `216K` (**true `172K`**, `SoloCond`) | **`172,328`** | `22,394.7` / `22,348 ms` | `7,784.7` | `181.8` / **181.9** | 3.10 (47.5%) | **17.04** | **`+31.7%`** vs `171d83a` hist `138.1` |
| **Glimmer `4K` Switchback** (`<48K`) | `3,412` | `309 ms` (srv) | `13,141.4` | `311.1` / **312.1** | 4.88 (26.9%) | **15.64** | **100% SHA-256 bit-exact** w/ initial `4K` |
| **Glimmer `135K` Needle (`PASS`)** | **`134,947`** | `15,364.3` / `15,322 ms` | `8,906.1` | `316.0` / **305.9** | 6.35 (55.7%) | 20.76 | `GLIMMER-V2-1BF5C39D` recalled (`128t` cap) |
| **Qwen4 `114K` Needle R1 / R2 (`PASS`)** | **`114,443`** | `4,298.8` / `4,283.6 ms` | **27,213–27,300** | `241.9`–`280.4` / **248.7–290.6** | `2.22`–`2.50` | **8.93 / 8.60** | **`+10.4%` R1 / `+29.0%` R2** vs `OLD 225.3` (`+7.1%` PP) |

### 5.3 Zero-Restart Elastic Concurrency (`--max-num-seqs auto`, `cache=0`, `preempted = 0`)

Unique Python prompts per request (`100% cache=0`, `0` lazy graph captures, idle `mapped_slot_vram_bytes = 0`). Glimmer `B=1/2/4/8` (`~1.2K` unique Python, `T=0, TG=128`) reports `sum_srv_dec`, Decode-Window Agg TG, and Agg E2E TG; Qwen4 `C=16` (`~1K` unique Python, `T=1.0, TG=256`).

![Zero-Restart Elastic Concurrency Scaling](docs/assets/concurrent-throughput.svg)

| Model & Batch | `OLD 171d83a` (`sum` / `ms/r`) | `65873c5` Cold (`sum` / `decWin` / `E2E`) | `65873c5` Warm (`sum` / `decWin` / `E2E`) | `65873c5` `ms/r` | Delta vs Same-Session `OLD` / `9096657` |
|---|---:|---:|---:|---:|---|
| **Glimmer `B=1`** (`128t, T=0`) | `207.8` / `17.32` | **`238.9`** / `238.6` / `162.8` | `229.6` / `228.8` / `168.2` | `15.99` / `15.68` | **`+15.0%` cold** (`-1.33 ms/r`) |
| **Glimmer `B=2`** *(first-run cold)* | `104.2` / `62.84` (`2.868s`) | **`482.3`** / **`476.1`** / `309.4` (`0.827s`) | **`428.3`** / `370.0` / `269.9` | **`14.43`** / `14.74` | **`+363%` cold! Beats `9096657` (`405.6`, `+18.9%`)!** |
| **Glimmer `B=4`** (`128t, T=0`) | `699.7` / `15.80` | `600.4` / `560.0` / `363.4` | `666.8` / `637.2` / `377.5` | `20.89` / `20.98` | Warm `decWin` `+2.7%` (`pt_avg 1637` vs `1273`) |
| **Glimmer `B=8`** (`128t, T=0`) | `1,058.4` / `21.73` | **`1,174.5`** / `984.0` / `559.4` | **`1,232.3`** / `922.5` / `521.1` | `21.26` / `20.93` | **`+11.0%` cold / `+16.4%` warm (beats `9096657` `1,141.7`!)** |
| **Qwen4 `C=16`** (`256t, T=1.0`) | `E2E 1,099.0` (`3.727s`) | **`1,844.4`** / `1,408.2` / **`1,115.7`** (`3.671s`) | — | **`20.52`** | **`+1.5%` E2E (`-0.14 ms/r`), `preempted=0`** |

*On the same zero-floor `--max-num-seqs auto` pool, `Glimmer-1.5` also scales seamlessly up to `C=32` (`2,869.96 tok/s` Decode-Win Agg / `1,281.96` E2E on `4c5f48f`, `preempted=0`).*

### 5.4 Lossless Gates, Chaos Mix, Vision/Tools & 3-Tier Cache Audit (`65873c5`)

![Production Resilience Audit: Chaos Mix, 3-Tier Cache and Feature Gates](docs/assets/multi-tenant-dogfood.svg)

- **Lossless Suffix & Feature Gates (`Glimmer-1.5`)**: `LUMENFOLD_SUFFIX_SPEC=1 vs 0` **4/4 SHA-256 bit-exact PASS** (`struct` `a1b1718e5f70`, `conv` `8444d22e3054`, `py1k`, `verbatim_copy` `58f6eb04b680`); Vision M-RoPE 2-turn **PASS** (Turn 1 `275.7` → Turn 2 `TTFT 55.5 ms`, **`484.5 tok/s`**, exact shape/color recall); Tool Calling **PASS** (`HTTP 200`, `228.7 ms`, valid `get_weather`); `logprobs=true` (`top_logprobs=5`) **PASS** (`39` finite logprobs, `228.5 ms`).
- **Chaos Mix + `/v1/control/qos` + Live Cancel (`Glimmer-1.5`, wall `21.65 s`)**: **`10/10`** non-cancelled HTTP 200 (`1× 140,667t` needle **`PASS`** [`8,100.4` PP / `229.3` TG] + `6×` chats + `2×` Vision + `1×` VIP `priority=100`); **`3/3`** mid-flight cancellations (`DELETE 200` → `finish=cancelled` in `0.36–0.47 s`); **VIP TTFT `90.8 ms`** client (`76 ms` server); isolated `:5095` poll **`p95 = 0.52 ms`**; `0` errors / `0` preemptions.
- **3-Tier Prefix Cache (`T=0.0`, `TG=128`, default `PREFILL_GRAPH=1`)**:

| Model & Mode | Prompt / `cache` | Park / Thaw (L2 · L3) | Client TTFT (Cold → L1 / L2 / L3) | Server Decode | Bit-Exactness Status |
|---|---:|---:|---:|---:|---|
| **Glimmer-1.5** (`DFlash + Suffix` ON) | `4,284` / `4,284` | `1.99`/`6.41` · `1.89`/`155.85 ms` | `389.0` → **`31.9` / `27.9` / `27.7 ms`** | `267–272` | **6/6 BIT-EXACT PASS** (`b037af019755fecd`, `host/disk_restores += 1`) |
| **Qwen4-35B** (`B4 --spec off`, `PREFILL_GRAPH=1`) | `3,498` / `3,498` | `2.14`/`5.35` · `1.91`/`78.01 ms` | `175.8` → **`9.0` / `6.0` / `6.5 ms`** | `267–269` | **6/6 BIT-EXACT PASS** (`3419cfeff40a7580`) |
| **Qwen4-35B** (`B1`/`B3-default`/`B3-fullhead` DFlash) | `3,498` / `3,498` | `3.96`/`6.95` · `35.72`/`72.58 ms` | `187.2` → **`9.0` / `7.1` / `7.2 ms`** | `310–311` | **VRAM == DDR5 == NVMe 3/3 BIT-EXACT** in all modes; see Sec. 4 for cold/restore DFlash note |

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
| `--ablation-file`, `--ablation-scale`, `--no-ablation` | bundled `1.0` | FP32 directional ablation (1-pass fused, `48` regs / `2 CTAs/SM`, isolated in prefix keys) |
| `--vision`, `--offload-vision`, `--vision-fp8` | off | C++ vision tower, zero-idle ViT offload, `MXFP8` vision projections |
| `--enable-prefix-caching`, `--prefix-cache-{host,disk}-gb` | off | L1 VRAM Radix + L2 pinned DDR5 + L3 `O_DIRECT` `xxHash64` NVMe |
| `LUMENFOLD_NVFP4_WINDOW_GEMM` / `LUMENFOLD_NVFP4_A16_W4A4_MIN_T` | `1` / `17` | TMA Split-K (`T <= 16`) & native `W4A4` FP4×FP4 crossover |
| `LUMENFOLD_NVFP4_FUSED_SOFTCAP` / `LUMENFOLD_ATTN_BATCH_WAVES` | `1` / `1` | Fused `out_mult + logit_softcap` in `nvfp4_sliced_k` & 1-wave batched GQA clamp (`B > 1`) |
| `LUMENFOLD_NVFP4_UNIFORM_SPLITS` / `LUMENFOLD_NVFP4_FUSE_GATE` | `1` / `1` | 64-key `UniformPages` (+ FP8 SWA clamp) & fused sigmoid output gate |
| `LUMENFOLD_SUFFIX_SPEC` / `LUMENFOLD_DFLASH_TREE_MAX_CTX` | `1` / `49152` *(dense)* | Conservative verbatim `SuffixAutomaton` drafter skip & dense `>= 48K` 5-arm `SoloCond` routing (`0` on QSA/GDN) |
| `LUMENFOLD_DFLASH_LOCAL_KV_FP8` / `LUMENFOLD_DFLASH_HOST_CODEBOOKS` | `0` / `0` | `0` keeps `BF16` DFlash local ring & GPU VRAM selector codebooks (`1` opts into FP8 / host fallback) |

- **Operational Notes**: `Muse-Glimmer-1.5` conversion expects ModelOpt `MIXED_PRECISION` safetensors (`NVFP4` MLPs + `W4A16_NVFP4` attn/head); under WSL2, oversized host/media budgets can hit Windows page-locked limits; `qwen4exp` carries ~50+ MiB BF16 GDN state per session (prefer `DELETE` + cold recompute for `< 2K` idle sessions).
- **Suites**: [`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) · [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) · [`bench/dogfood_suite.py`](bench/dogfood_suite.py) · [`bench/soak_suite.py`](bench/soak_suite.py).

---

## 9. License & Upstream Attribution

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating Apache-2.0 extensions adapted from [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all), MIT kernels/utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE).
