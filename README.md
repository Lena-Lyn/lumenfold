# Lumenfold

**Zero-Python C++20 / CUDA 20 universal elastic local inference engine — turning consumer and workstation GPUs (`sm_120a` Blackwell, `sm_90a` Hopper, `sm_89` Ada) into extreme-performance local compute workers for cloud SOTA orchestrators.**

English | [简体中文](README.zh-CN.md) · **Verified Release Build:** `v5` RC (`liblumenfold.so` `43f08f09`, **`OVERALL: PASS`** — `0` failures, `0` errors, 100% default flags)

- **Deep-dive docs:** [Architecture (EN)](docs/architecture.md) · [架构设计 (ZH)](docs/architecture.zh-CN.md) · [Control Plane API (EN)](docs/control-plane.md) · [控制面 API 手册 (ZH)](docs/control-plane.zh-CN.md)

![Cloud SOTA Orchestrator to Elastic Local GPU Worker](docs/assets/distributed-worker-pool.svg)

---

## 1. Why Lumenfold

Conventional local inference stacks force an artificial choice: optimize for one low-latency chat window while DDR5 and NVMe sit idle, or pre-slice VRAM into fixed concurrency slots that slash context ceilings and force restarts whenever traffic shifts between solo deep reasoning and multi-agent bursts.

Lumenfold unifies GPU VRAM, pinned host DDR5, and `O_DIRECT` NVMe into **one zero-floor elastic compute worker** steered by cloud SOTA orchestrators (or interactive clients) over a physically isolated HTTP control plane:

1. **Zero-Preset Elastic CUDA VMM (`--max-num-seqs auto`, `floor_slots = 0`)**: Exposes **`128` virtual lanes** via CUDA Driver VMM (`cuMemMap`/`cuMemUnmap`) with zero idle per-slot VRAM lock-in (`mapped_slot_vram_bytes = 0` verified at boot idle and post-run idle on both flagship models). Scale seamlessly from solo `1M` reasoning to **`C=64`** heterogeneous bursts inside the same process — **zero restarts, zero preemptions**.
2. **Native `1M` Pure-VRAM Context (`--max-model-len auto`, `YaRN = OFF`)**: Clamps logical context to native **`1,048,576` tokens** (`yarn_enabled = false`, `rope_scaling_factor = 1.0`) over 64-token paged `NVFP4`/`FP8`/`INT8`/`BF16` KV pools — no per-lane context slicing, no silent RoPE distortion.
3. **Solo Bandwidth-Roofline Speed + `C=64` Tensor-Core Throughput**: Combines Blackwell `sm_120a` `W16` 1× KV scans, register-halved `nvfp4_window_gemm`, fused SM120 Cluster DSMEM `reduce_ks + directional_ablate`, `SoloCond`, and `C=64` smooth-taper concurrency — delivering up to **`316.8 / 522.2 tok/s`** solo chat, **`1,023.3 tok/s`** structured JSON (`1,119.9 tok/s` verbatim copy), **`1,352.6 tok/s`** Glimmer warm `B=8`, and **`2,159.7 E2E / 3,447.5 decWin` (`conv`)** to **`3,964.9 E2E / 5,954.4 decWin` (`struct`)** at `C=64` on a single 32 GiB GPU.
4. **3-Tier Prefix Cache with Cross-Midnight Survival (`VRAM / 16 GiB DDR5 / 16 GiB O_DIRECT NVMe`)**: Active kernels read L1 VRAM only (64-token Radix tree, 2-hit promotion, SHA-256 chain keys). Named `session_id` states in VRAM are **never implicitly evicted**; orchestrators explicitly `park`/`thaw` across page-locked DDR5 (`HostKvPool`) and `4 KiB`-aligned `O_DIRECT` NVMe (`FileKvStore`, `SGK2`, dual `xxHash64`) — or `DELETE` short sessions and recompute cold at **`15K–27.7K tok/s`**. Implicit `strftime_now()` wall-clock date injection is **OFF by default (Option A)** so crossing midnight `00:00` never invalidates cached prompts.
5. **Physical-Isolation Bitter-Lesson Control Plane (`--control-port 5095`)**: Serves **11 `/v1/control/*` routes + `/health`** on a dedicated HTTP socket + 16-thread pool (**`p95 = 0.55 ms`** under peak chaos load). The engine owns exact physical telemetry (27 fields) and deterministic mechanisms (`/priority`, `/requests` cancel, `/park`, `/thaw`, `/qos` VIP isolation); external orchestrators own 100% of policy.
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

## 3. Blackwell `sm_120a` Engineering Upgrades (`v5` RC `43f08f09`)

Requires **CUDA `>= 13.0`** (185 W8/NVFP4 kernels declare 49–97 KiB static shared memory). This release ships six major Blackwell `sm_120a` and runtime upgrades:

- **`W16` 1× KV Scan + Global NVFP4 Decoupling**: Scans paged NVFP4 global KV once per tile and decouples global decode from SWA rings — lifting Glimmer `8K/16K/32K/64K` to **`271.0 / 272.0 / 228.8 / 199.6 tok/s`** and true `172K` (`172,317t`) to an all-time record **`196.3 tok/s`** (`cli 206.1`).
- **`nvfp4_window_gemm` Register Halving (`207 → 96–124 regs`, `0` spills) & `o_proj KS=4`**: Halves register pressure across small-`T` TMA Split-K projections with zero spills and adds `o_proj KS=4` parallelism — pushing Glimmer `conv_T0` to **`316.8 tok/s`** (`14.02 ms/r`) and `prose_T0.6` to **`218.3 tok/s`** (`+9.7%` over `Basalt int8` `199`).
- **Fused `reduce_ks + directional_ablate` SM120 Cluster DSMEM & `argmax` PDL Zeroing (`-50 µs` stall)**: Fuses Split-K reduction with 104-vector FP32 directional ablation via Blackwell Cluster DSMEM and replaces blocking `argmax` zeroing with PDL Compute-Engine zeroing.
- **`B >= 2` `dflash_head_topk TileTokens=32` (`cols <= 64`) + `fused_split / swiglu T=32` & Conservative `SuffixAutomaton`**: Accelerates batched drafting and MLP epilogues — delivering **`Warm B=8 = 1,352.6 tok/s`** (all-time record, `+211` over `9096657`), **`Cold B=2 = 430.6 tok/s`** (`0` stalls, `11.7–16.3 s` boot, `graphs 66/256 MiB`), and **`verbatim_copy_T0 = 1,119.9 tok/s`** (`12.67 ms/r`, `14.19 tpr`, SHA bit-exact).
- **`Qwen4` `SoloCond` + `C=64` Zero-Cliff Stack**: Unifies `SoloCond` (`conv_T0` **`464.9 mean / 500.0 med / 522.2 peak`** at `5.72 ms/r`; `struct_T0` **`1,023.3`** at `6.89 ms/r`), `C=64` smooth taper, `LUMENFOLD_CHECKPOINT_MAX_CONCURRENCY=16` (`-862` to `-924 MiB` slot VRAM → `1.24 GiB` free at `C=64`), Sparse MoE `LUMENFOLD_SPARSE_MOE_TRTLLM_MIN_T=64`, QSA `FP8 MMA` & `cluster_topk <= 512`, Decode `W8A8`, and `B > 1` fused GDN conv — eliminating the `C=64` `-67%` throughput cliff and `7.90 s` TTFT stall (`Q4_struct C=64`: **`3,964.9 E2E / 5,954.4 decWin`**, **`1,381–1,384 ms` TTFT — `3 ms` flat spread!**).
- **Option A Cross-Midnight Prefix-Cache Survival (`--template-date` / `chat_template_kwargs.current_date`)**: Keeps implicit `strftime_now()` wall-clock date injection **OFF by default** (`144t` default vs `155t (+11t)` with explicit `current_date` on both OpenAI & Anthropic APIs), so crossing `00:00` midnight never invalidates cached prompts across VRAM, DDR5, or NVMe.

![Single-Round Decode Anatomy and >=48K Scaling](docs/assets/round-anatomy.svg)

---

## 4. Benchmark Methodology & Anti-Faking Disclosure

Every number in Section 5 is verbatim from our `v5` RC dual-model verification on a single **RTX 5090 (32,607 MiB)** (`liblumenfold.so` `43f08f09`, `lumenfold-engine` `5b5110af`, **`OVERALL: PASS`** — `0` script failures, `0` CUDA/OOM/segfault errors, **100% default flags** on both models):

1. **Binary & Library Provenance**: Strict `/proc/$PID/maps` (`liblumenfold.so`) + `/proc/$PID/exe` (`lumenfold-engine`) SHA-256 assertions passed on **3/3 launches** (`glimmer_main`, `qwen4_main`, `qwen4_b4_specoff`); GPU verified at `0` prior and `0` post compute processes.
2. **Dual-Source Ground Truth & Zero Cache Cheating**: Every probe pairs client-side SSE timing with raw `lumenfold-engine` logs. Every cold test executes `POST /v1/control/prefix-cache/clear {"tier": "all"}` and asserts **`cache=0` / `reuse=full_reset`** on 100% of cold server lines.
3. **Real Non-Repetitive Corpus & Strict Workload Separation**: The `1K–172K` ladder and `>114K` needles use real Python 3.12 stdlib `.py` modules (zero repeated filler). Daily chat (`conv`, `prose`, `zh`) and Python code are strictly separated from **Structured JSON (200-object array)** (`struct`) and **Verbatim Long-Copy** (`verbatim_copy`), with mean, median, and `min–max` reported and zero `k=0` headline inflation.
4. **Transparent Trade-Offs & Hardware Boundaries**:
   - **Glimmer `struct_T0_low` trajectory note**: `893.6 tok/s` (`12.48 tpr`, `13.97 ms/r`, `r1==r2` exact) runs faster per round than `v3` (`13.97` vs `14.56 ms/r`), while total tok/s sits below `v3` `1,018.3` / Basalt `999` due to `12.48` vs `14.83` greedy trajectory acceptance.
   - **`Qwen4` `C=64` transient ingestion queue**: Simultaneous 64-way HTTP ingestion shows brief `queued = 15` (`conv`) / `24` (`struct`) while requests enter chunked prefill; all 64 then run in lockstep `active = 64` (`64/64 dflash`, `0` preemptions, `1.24 GiB` free VRAM) with flat TTFT (`p95 == max`).
   - **`Qwen4` 32 GiB `1M` Envelope & `FileKvStore` Non-Persistence**: `Qwen4` (`21.19 GiB` weights, `1,179,648` idle `auto` KV tokens, `7.05 GiB` free) cannot fit full `1M` prefill + workspace + `512 MiB` headroom in 32 GiB (use DDR5/NVMe tiering or cap `--max-model-len`; Glimmer holds `2,834,432` KV tokens with `10.72 GiB` free). L3 NVMe (`FileKvStore`) serves explicit in-process `park`/`thaw` and LRU spill; it does **not** auto-hydrate the in-memory Radix tree across cold restarts.
   - **3-Tier Cache Determinism**: `Muse-Glimmer-1.5` passes **6/6 bit-exact (`89c10ef8d0aeef68`)** with `DFlash-2` + `SuffixAutomaton` ON; `Qwen4` passes **6/6 bit-exact (`f63889409b4ab44d`)** under `B4 --spec off` (default `PREFILL_GRAPH=1`), and VRAM/DDR5/NVMe serialization is lossless across tiers; use `--batch-invariant` (disables `--spec`/cache) when strict cross-batch greedy determinism is required under speculative decoding.

---

## 5. RTX 5090 Verified Benchmarks (`v5` RC `43f08f09`, 100% Default Flags)

Unified launch flags: `--vision --offload-vision --max-num-seqs auto --max-model-len auto --kv-capacity auto --elastic-kv --kv-admission ondemand --kv-cache-dtype nvfp4 --enable-prefix-caching --prefix-cache-host-gb 16 --prefix-cache-disk-gb 16 --spec dflash --spec-adaptive --control-port 5095` (`Glimmer`: `--draft-tokens 15`, 104 ablation ON; `Qwen4`: `--vision-fp8 --draft-tokens 7`).

![RTX 5090 Dual-Flagship Benchmark Comparison](docs/assets/dual-model-5090.svg)

### 5.1 Single-Stream Benchmarks (`B=1`, `cache=0` Before Every Run)

| Model | Fixture & Regime *(Strict Label)* | `n` | In / Gen | `v5` Server Mean / Med (`Min–Max`) tok/s | Client Med | `tpr` | `ms/r` | Notes / Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Glimmer-1.5** | `conv` (`T=0.0`, `low`) | 2 | `164` / `512` | **316.80** / **316.8** (`313.7–319.9`) | 306.3 | 4.44 | **14.02** | **`+23.5`** vs `v3` (`293.3`), `r1==r2` exact |
| **Glimmer-1.5** | `conv` (`T=0.6, p=0.95, k=20`, `low`) | 3 | `164` / `512` | **276.43** / **264.8** (`256.1–308.4`) | 255.7 | 3.87 | **14.02** | Peak **`308.4`**; beats `v3` (`275.9`) |
| **Glimmer-1.5** | `prose` (`T=0.6, p=0.95, k=20`, `low`) | 2 | `148` / `512` | **218.30** / **218.3** (`207.8–228.8`) | 210.4 | 3.04 | **13.95** | **Beats Basalt `199` by `+9.7%`!** |
| **Glimmer-1.5** | `zh` (`T=0.0`, `low`, Chinese) | 2 | `168` / `512` | **218.40** / **218.4** (`216.2–220.6`) | 210.3 | 3.04 | **13.92** | `r1==r2` exact |
| **Glimmer-1.5** | **`struct` (Structured JSON, 200-obj)** (`T=0.0`, `low`) | 2 | `223` / `1024` | **893.60** / **893.6** (`892.8–894.4`) | 868.9 | 12.48 | **13.97** | `r1==r2` exact *(see Sec. 4 note)* |
| **Glimmer-1.5** | **`verbatim_copy` (Verbatim Long-Copy)** (`T=0.0`) | 2 | `702` / `512` | **1,119.85** / **1,119.9** (`1,111.3–1,128.4`) | 1,102.9 | **14.19** | **12.67** | **NEW RECORD (`+61.7` vs `v3`), SHA exact** |
| **Qwen4-35B** | `conv` (`T=0.0`, `SoloCond`) | 3 | `48` / `512` | **464.93** / **500.0** (`372.6–522.2`) | 485.4 | 2.64 | **5.72** | Peak **`522.2 tok/s`** |
| **Qwen4-35B** | `conv` (`T=0.6, p=0.95, k=20`, `SoloCond`) | 3 | `48` / `512` | **469.00** / **494.6** (`404.3–508.1`) | 481.4 | 2.70 | **5.78** | Peak **`508.1 tok/s`** |
| **Qwen4-35B** | `prose` (`T=0.0`, `SoloCond`) | 2 | `29` / `512` | **390.15** / **390.2** (`384.2–396.1`) | 377.4 | 1.98 | **5.09** | Sub-5.1 ms/round |
| **Qwen4-35B** | **`struct` (Structured JSON, 200-obj)** (`T=0.0`) | 2 | `108` / `1024` | **1,023.25** / **1,023.3** (`1,016.2–1,030.3`) | 998.4 | 7.05 | **6.89** | **`1,000+ tok/s`** structured JSON |

### 5.2 Real Python 3.12 Long-Context Ladder (`1K–172K`, `W16` 1× KV Scan) & `>114K` Needles (`T=0`, `cache=0`, `YaRN=OFF`)

![Long-Context Cold Prefill and Decode Curve](docs/assets/prefill-curve.svg)

| Point & Regime | Actual Tok | Client / Server TTFT | Server PP (tok/s) | Client / Server TG | `tpr` (`acc%`) | `ms/r` | Highlights |
|---|---:|---:|---:|---:|---:|---:|---|
| Glimmer `1K` (`PackedTree`) | `1,046` | `186.1` / `166 ms` | `8,548.2` | `301.8` / **303.7** | 4.38 (24.7%) | **14.42** | `-1.27 ms/r` vs `v3` |
| Glimmer `4K` (`PackedTree`) | `3,401` | `346.8` / `319 ms` | `12,324.3` | `254.7` / **254.6** | 4.06 (21.7%) | 15.95 | `4K_switchback`: **`269.3`** (SHA exact) |
| Glimmer `8K` (`PackedTree`) | `7,815` | `574.2` / `549 ms` | **15,619.2** | `269.8` / **271.0** | 4.10 (21.3%) | **15.13** | `+30.0 tok/s` vs `v3` |
| Glimmer `16K` (`PackedTree`) | `17,071` | `1,194.5` / `1,167 ms` | `15,376.7` | `272.7` / **272.0** | 4.23 (23.0%) | **15.55** | `+13.8 tok/s` vs `v3` |
| Glimmer `32K` (`PackedTree`) | `31,597` | `2,284.9` / `2,256 ms` | `14,501.0` | `227.1` / **228.8** | 3.71 (19.9%) | **16.22** | `-1.90 ms/r` vs `v3` |
| Glimmer `64K` (`Boundary`) | `48,878` | `3,829.3` / `3,767 ms` | `13,293.5` | `208.0` / **199.6** | 3.07 (28.2%) | **15.38** | Beats `v3` (`197.6`) |
| Glimmer `127K` (`SoloCond >=48K`) | `126,593` | `13,573.7` / `13,538 ms` | `9,458.0` | `165.6` / **167.5** | 2.80 (27.6%) | **16.72** | `W16` 1× KV scan |
| Glimmer **`172K`** (`SoloCond >=48K`) | **`172,317`** | `21,816.3` / `21,742 ms` | `7,999.9` | **206.1** / **196.3** | 3.41 (35.2%) | **17.37** | **NEW RECORD** (beats `v3 181.9`, `9096657 192.2`) |
| **Glimmer `135K` Needle (`PASS`)** | **`134,934`** | `15,081.7` / `15,049 ms` | `9,066.1` | `346.2` / **339.8** | 5.89 (41.1%) | **17.33** | `in_content=True` (`+33.9 tok/s` vs `v3`) |
| **Qwen4 `114K` Needle R1 / R2 (`2/2 PASS`)** | **`114,447`** | `4,216.9` / `4,226.7 ms` | **27,756 / 27,679** | `225.7` / **331.2** → **236.8 / 352.7** | `2.05` / `2.47` | **8.66 / 7.00** | `in_content=True` (`352.7 tok/s` warm) |

### 5.3 Zero-Restart Elastic Concurrency (`Glimmer B=1..8` & `Qwen4 C=16 / 32 / 64` Zero-Cliff)

Every request runs cold (`cache=0`) on the same live `--max-num-seqs auto` process (`0` restarts, `0` preemptions, `0` idle slot VRAM). `Qwen4` `C=16/32/64` (`TG=256`, **`64/64 dflash`**, `0 n/a`) completely eliminates the previous `C=64` `-67%` throughput cliff and `7.90 s` TTFT stall (`1.24 GiB` free VRAM remaining at `C=64`!):

![Zero-Restart Elastic Concurrency Scaling](docs/assets/concurrent-throughput.svg)

| Model & Batch | `E2E tok/s` | `decWin tok/s` | `sum_srv` | `wall` | `TTFT p50 / p95 / max` | `slot / freeMin` | `tpr / ms/r` | Highlights |
|---|---:|---:|---:|---:|---|---|---:|---|
| **Glimmer Cold `B=2`** (`~1.2K, 128t`) | `264.4` | `399.8` | **430.6** | `0.968 s` | `327.8 / 327.9 / 327.9 ms` | — | `3.04 / 14.16` | **0 stalls** (`11.7–16.3 s` boot, `66/256 MiB` graphs) |
| **Glimmer Warm `B=1 / 2 / 4`** (`128t`) | `163 / 282 / 355` | `221 / 435 / 578` | **`223.5 / 439.8 / 704.7`** | `0.79 / 0.91 / 1.44 s` | `207 / 318 / 555 ms` (p50) | — | `15.26 / 13.57 / 17.56 ms/r` | Smooth sub-18 ms/r scaling |
| **Glimmer Warm `B=8`** (`128t`) | `580.9` | **1,103.4** | **1,352.6** | `1.763 s` | `834.6 / 835.4 / 835.4 ms` | — | `3.21 / 18.99` | **NEW RECORD** (`+120` vs `v3`, `+211` vs `9096657`) |
| **Qwen4 `conv C=16`** (`T=1.0, 256t`) | **1,351.6** | **1,577.3** | `2,006.6` | `3.030 s` | `434 / 438 / 438 ms` | `2,344 / 4,299 MiB` | `2.46 / 19.57` | `16/16 dflash`, `pre=0` |
| **Qwen4 `conv C=32`** (`T=1.0, 256t`) | **1,923.5** | **2,541.5** | `3,402.7` | `4.259 s` | `1,036 / 1,051 / 1,051 ms` | `3,322 / 3,273 MiB` | `2.37 / 22.29` | `32/32 dflash`, `pre=0` |
| **Qwen4 `conv C=64`** (`T=1.0, 256t`) | **2,159.7** | **3,447.5** | **4,812.0** | **7.586 s** | **`2,834 / 2,972 / 2,986 ms`** | **`5,346 / 1,243 MiB`** | `2.27 / 30.30` | **`64/64 dflash`**, **`-924 MiB` VRAM**, **`3.3×` headroom** *(vs `7.90s` stall before!)* |
| **Qwen4 `struct C=16`** (`T=0, 256t`) | **2,521.7** | **2,900.5** | `4,042.6` | `1.624 s` | `212 / 213 / 213 ms` | `2,346 / 4,281 MiB` | `5.13 / 20.28` | `16/16 dflash`, `pre=0` |
| **Qwen4 `struct C=32`** (`T=0, 256t`) | **3,140.8** | **3,974.7** | `4,728.9` | `2.608 s` | `547 / 549 / 550 ms` | `3,388 / 3,239 MiB` | `3.05 / 20.65` | `32/32 dflash`, `pre=0` |
| **Qwen4 `struct C=64`** (`T=0, 256t`) | **3,964.9** | **5,954.4** | **8,150.9** | **4.132 s** | **`1,381 / 1,384 / 1,384 ms`** | **`5,350 / 1,237 MiB`** | `3.57 / 28.00` | **`3 ms` flat TTFT spread across all 64 lanes! `+58.3%` decWin vs `v4`!** |

### 5.4 Feature Gates, Chaos Mix, 3-Tier Cache & Verified Terminal Runs (`v5` RC `43f08f09`)

![Production Resilience Audit: Chaos Mix, 3-Tier Cache and Feature Gates](docs/assets/multi-tenant-dogfood.svg)

- **Option A & Feature Gates (`Glimmer-1.5`)**: Boot **`16.30 s`** (`res 9.79 s`, `graphs 66/256 MiB`, `10.72 GiB` free), idle `mapped_slot_vram_bytes = 0` (`11.17 GiB` boot / `10.92 GiB` post); Option A verified (`"Say OK."` = **`144t`** default vs **`155t (+11t)`** with explicit `current_date`); Vision 2-turn **PASS** (`331.9` → Turn 2 **`TTFT 37.5 ms / TG 499.5 tok/s`**); Tool Calling **PASS** (`get_weather`, `226 ms`); `logprobs=true` **PASS** (`40` finite tokens, `387.9 tok/s`).
- **Chaos Mix + `/v1/control/qos` + Live Cancel (`wall 21.08 s`)**: **`10/10`** non-cancelled HTTP 200 (`1× 140,656t` needle **`PASS`** [`8,345.8` PP / `266.7` TG] + `6×` chats + `2×` Vision + `1×` VIP `priority=100`); **`3/3`** mid-flight cancellations (`DELETE 200` → `finish=cancelled` in `0.35–0.46 s`); **VIP TTFT `170.2 ms`** (`156 ms` server); isolated `:5095` poll **`p95 = 0.55 ms`**; `0` errors / `0` preemptions.
- **3-Tier Prefix Cache (`T=0.0`, `TG=128`, default `PREFILL_GRAPH=1`)**:

| Model & Mode | Prompt / `cache` | Park / Thaw (L2 · L3) | Client TTFT (Cold → L1 / L2 / L3) | Server Decode | Bit-Exactness Status |
|---|---:|---:|---:|---:|---|
| **Glimmer-1.5** (100% default flags) | `4,273` / `4,273` | `1.95`/`6.60` · `2.25`/`106.0 ms` | `385.6` → **`29.9` / `25.6` / `26.4 ms`** | `295–313` | **6/6 BIT-EXACT PASS** (`89c10ef8d0aeef68`, `host/disk_restores += 1`) |
| **Qwen4-35B** (`B4 --spec off`, `PREFILL_GRAPH=1`) | `3,498` / `3,498` | `2.17`/`5.20` · `2.05`/`74.24 ms` | `179.0` → **`8.4` / `7.0` / `6.3 ms`** | `268–270` | **6/6 BIT-EXACT PASS** (`f63889409b4ab44d`, `boot/post idle VRAM = 0`) |

#### Verified Terminal Captures (`v5` RC `43f08f09`)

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

# OpenAI / Anthropic inference (:5094) — optional per-request chat_template_kwargs.current_date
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
| `--template-date` / `--no-template-date` / `LUMENFOLD_TEMPLATE_DATE` | `0` (off) | Option A cross-midnight prefix-cache survival (disables implicit `strftime_now()`; per-request opt-in via `chat_template_kwargs.current_date`) |
| `--kv-cache-dtype`, `--spec`, `--draft-tokens`, `--spec-adaptive` | `auto` / off | `nvfp4`/`fp8`/`int8`/`bf16` KV; `dflash`/`mtp` + adaptive controller |
| `--ablation-file`, `--ablation-scale`, `--no-ablation` | bundled `1.0` | FP32 directional ablation (SM120 Cluster DSMEM fused `reduce_ks + ablate`, isolated in prefix keys) |
| `--vision`, `--offload-vision`, `--vision-fp8` | off | C++ vision tower, zero-idle ViT offload, `MXFP8` vision projections |
| `--enable-prefix-caching`, `--prefix-cache-{host,disk}-gb` | off | L1 VRAM Radix + L2 pinned DDR5 + L3 `O_DIRECT` `xxHash64` NVMe |
| `LUMENFOLD_CHECKPOINT_MAX_CONCURRENCY` | `16` | Caps eager turn-checkpoint VRAM allocation under high-concurrency bursts (`-862` to `-924 MiB` at `C=64`) |
| `LUMENFOLD_SPARSE_MOE_TRTLLM_MIN_T` | `64` | Threshold routing large-batch Sparse MoE decode to SM120 TRT-LLM grouped CUTLASS kernels |
| `LUMENFOLD_NVFP4_WINDOW_GEMM` / `LUMENFOLD_NVFP4_FUSED_SOFTCAP` | `1` / `1` | Register-halved TMA Split-K (`96–124 regs`, `0` spills) & fused `out_mult + logit_softcap` |
| `LUMENFOLD_NVFP4_UNIFORM_SPLITS` / `LUMENFOLD_ATTN_BATCH_WAVES` | `1` / `1` | 64-key `UniformPages` (+ `W16` 1× KV scan) & 1-wave batched GQA clamp (`B > 1`) |
| `LUMENFOLD_SUFFIX_SPEC` / `LUMENFOLD_DFLASH_TREE_MAX_CTX` | `1` / `49152` *(dense)* | Conservative verbatim `SuffixAutomaton` drafter skip & dense `>= 48K` `SoloCond` routing (`0` on QSA/GDN) |
| `LUMENFOLD_DFLASH_LOCAL_KV_FP8` / `LUMENFOLD_DFLASH_HOST_CODEBOOKS` | `0` / `0` | `0` keeps `BF16` DFlash local ring & GPU VRAM selector codebooks (`1` opts into FP8 / host fallback) |

- **Operational Notes**: `Muse-Glimmer-1.5` conversion expects ModelOpt `MIXED_PRECISION` safetensors (`NVFP4` MLPs + `W4A16_NVFP4` attn/head); under WSL2, oversized host/media budgets can hit Windows page-locked limits; `qwen4exp` carries ~50+ MiB BF16 GDN state per session (prefer `DELETE` + cold recompute for `< 2K` idle sessions).
- **Suites**: [`bench/glimmer15_verify.py`](bench/glimmer15_verify.py) · [`bench/qa_full_matrix.py`](bench/qa_full_matrix.py) · [`bench/dogfood_suite.py`](bench/dogfood_suite.py) · [`bench/soak_suite.py`](bench/soak_suite.py).

---

## 9. License & Upstream Attribution

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Independent community derivative of [`invergent-ai/surogate`](https://github.com/invergent-ai/surogate) (Apache-2.0, derived from [`Neroued/ninfer`](https://github.com/Neroued/ninfer)), incorporating Apache-2.0 extensions adapted from [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all), MIT kernels/utilities from [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`gpillon/ignis`](https://github.com/gpillon/ignis), and Apache-2.0 prefix-cache logic from SGLang. Not affiliated with or endorsed by any upstream organization; see [`NOTICE`](NOTICE).
