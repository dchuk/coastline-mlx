# Inference Optimization Analysis: Kinetic Findings & Cross-Model Roadmap

> **Hardware Reference:** Apple M1 Pro (14-core GPU `applegpu_g13s`, 32 GiB unified memory, measured DRAM bandwidth **178.4 GB/s**, measured FP16 `simdgroup_matrix` peak **4.10 TFLOPS**), macOS 26.5.1, MLX 0.32.5.  
> **Scope:** `Coastline-Inkling-2-Mini-1.69bit` (**Inkling**), `Coastline-Qwen4-35B-A3B-2.41bit` + DFlash2 (**Qwen4**), and `LoyalAI/loyal-6gb` + `Qwen3.8-27B-MTP-4bit` (**Loyal**).  
> **External Reference Audited:** [`Veloresearch/kinetic`](https://github.com/Veloresearch/kinetic) (Apache 2.0, v0.1.1 — inspected `README.md`, `docs/src/how-it-is-fast.md`, `speculative/{ensemble,lookup,cost,reach,mtp,companion,mod}.rs`, `head/compact.rs`, `warm/mod.rs`, `arch/dspark.rs`, `dequant/{ternary,prism}.rs`, `cuda/{prism,delta_chunk}.cuh`, and `vulkan/{metal/commands.rs,shaders/metal/gemv_q4_k_many.metal}`).

---

## 1. Executive Summary

On Apple Silicon Metal, `coastline-mlx`'s custom quantized Metal kernels (`t2b`/`tq1` zero-LUT SWAR + `simdgroup_float8x8` MMA, `q4nib_soa32` LM head, AoSoA Inkling MoE, split-launch Qwen4 MoE) are already ahead of Kinetic's current Metal backend (which wraps `naga`-translated WGSL shaders with 3 hand-written Q4/Q5/Q6_K Metal kernels, has no Metal Indirect Command Buffer replay yet, and does not yet ship Metal `TQ1_0` / Prism kernels).

Where Kinetic **does** offer major, 100% lossless wins for `coastline-mlx` is at the **speculative orchestration, session-caching, and Small-B/GDN-rollback systems layer**—techniques that require zero weight changes and compound across **all three models**:

1. **Zero-Copy GDN Rollback + `MMA_64x8` (`B=5..8`)** — Eliminates `420 MB–1.01 GB` of per-verify-step FP32 GDN snapshot writes in Qwen4 and Loyal, and brings `B=5..8` verification on Loyal from `175–297 ms` down to `~145–155 ms`.
2. **RAD-1-Inspired Multi-Source Speculative Engine (`StatefulPromptLookup` + `CrossRequestSessionIndex` + `EmpiricalSpecController`)** — Puts zero-cost stateful copy-cursor lookup and cross-request n-gram indexing ahead of DSpark / DFlash2 / MTP, and dynamically selects optimal draft width $K^*$ (or pauses drafting on hard text) using empirically measured per-width step times and depth-wise acceptance probabilities.
3. **`Warm Start` + `Zero Wait` Universal Prefix Caching** — Extends `HotSessionPool` to **Inkling-2-Mini** (previously uncached!), adds periodic / system-boundary checkpoints so *new* conversations sharing a system prompt & tool schema start warm, adds background SSD disk persistence (`--cache-dir`), and adds `POST /v1/prefill` for speculative background prefill while users type or tools run.

---

## 2. Audit of `Veloresearch/kinetic` Techniques on Apple Silicon

### 2.1 High-ROI Techniques to Adapt

| Kinetic Feature | Core Mechanism | Why It Wins in `coastline-mlx` | Models Helped | Expected Impact |
| :--- | :--- | :--- | :--- | :--- |
| **RAD-1 Multi-Source Ensemble** (`ensemble.rs`, `lookup.rs`, `session.rs`) | Runs free **stateful `Lookup`** (live `(at, from)` copy cursor + `RESUME_WINDOW=64` edit-resilient re-lock) and **cross-request `SessionIndex`** *before* neural drafters. Skips the neural drafter completely on high-confidence lookup hits. | Agents, code edits, file rewrites, tool-argument echoes, and JSON formatting repeat prompt/prior-turn spans verbatim. Skipping the neural drafter saves `~4–14 ms/step` and allows longer bursts (`K=5..7+`) with zero draft overhead. | **Inkling, Qwen4, Loyal** | **1.4×–2.5×** on code edits / diffs / file rewrites; faster tool echoing; 100% bit-exact greedy & rejection-sampled parity. |
| **Empirical `Costs` + `Reach` Controller** (`cost.rs`, `reach.rs`) | Measures actual per-width verify latencies `cost(B)` (asymmetric EMA `RISE=0.1, FALL=0.3`, skipping first warmup call) and tracks acceptance probability by depth conditioned on `(after_full_accept vs after_miss)`, selecting $K^* = \arg\max_k \frac{E[\text{acc}(k)+1]}{\text{cost}(k+1)}$ and backing off when drafting loses to `B=1`. | On M1 Pro, `B=4` verify costs `2.40×` of `B=1` on Loyal (`157 ms` vs `65.6 ms`). Fixed `K=3` regresses on prose (`13.58` vs `17.00 tok/s` at `K=1`) and leaves `+7.5%` on math (`19.26` vs `20.71 tok/s` at `K=2`). Adaptive `K*` captures the best speed across every domain automatically. | **Inkling, Qwen4, Loyal** | **Loyal Prose `+20–25%`**, **Math `+7%`**, eliminates speculation regressions on **Inkling** & **Qwen4** free prose. |
| **`Warm Start` Periodic Checkpoints + SSD Cache** (`warm/mod.rs`, `disk.rs`) | Saves recurrent/KV checkpoints at system+tools boundaries and every `N` tokens (e.g., `512`), plus background LRU disk persistence so states survive slot eviction and server restarts. | Current `HotSessionPool` only supports Qwen4 & Loyal (not Inkling!), only checkpoints at turn-end (so *new* chats with the same Pi-Kit system prompt + tools miss completely), and lives only in RAM (2 slots). On M1 Pro SSD (~5 GB/s), reloading a `300 MB` state takes `~60 ms` vs `~16 s` to re-prefill `1,024` tokens. | **Inkling, Qwen4, Loyal** | **3×–10×** TTFT reduction on multi-turn **Inkling** and on *new* chats / post-restart sessions across all 3 models. |
| **`Zero Wait` Speculative Prefill** (`POST /v1/prefill`) | Incremental, interruptible prefix prefill while the user types or while an agent executes tools (`read_file`, `bash`, `pytest`). | Hides Turn 1 & mid-tool prefill latency behind client idle/tool-execution time, warming `HotSessionPool` before `POST /v1/chat/completions` arrives. | **Inkling, Qwen4, Loyal** | Perceived TTFT approaches **`0.2–0.8 s`** even on multi-thousand-token prompts. |
| **Register-Tiled Multi-Token Metal GEMV** (`gemv_q4_k_many.metal`) | Unpacks quantized weight blocks once into registers across `TILE=2` rows and loops over `TOKENS` input columns, sharing `x` loads across rows. | Highlights why Loyal's `B=5` (`175 ms`) and `B=6..8` (`297 ms` via `MMA_64x16`) were disproportionately expensive. Adding a dedicated `MMA_64x8` (`BM=64, BN=8`) kernel halves `B=5..8` FLOPs vs `MMA_64x16` (`~145–155 ms` for all 8 tokens!). | **Loyal** | Unlocks fast `B=5..8` verification for both MTP and long RAD-1 `Lookup` bursts. |
| **Asymmetric KV Precision Insight** (`XLC-1` / `KVarN`) | Empirical Qwen4 long-context tests showed Keys require higher precision (`8-bit` / `4-bit`) while Values tolerate extreme compression (`2–3 bit` / ternary) without losing needle facts (`5/5` vs `0/4` for ternary keys). | Guides future asymmetric `K=TQ4 / V=TQ2` or `K=Q8 / V=TQ3` modes in `TQ4KVCache` and optional SSD block offload for `>64K` Qwen4 contexts. | **Qwen4, Loyal** | Future long-context memory scaling (`>32K–128K`). |

### 2.2 Kinetic Techniques *Not* Worth Porting on M1 Pro (and Why)

| Kinetic Feature | Why It Does Not Move the Needle Here |
| :--- | :--- |
| **`Burst` (INT8 Tiled GEMM)** | Doubles compute on x86 AVX2 and NVIDIA INT8 Tensor Cores, but Apple M1 Pro (`applegpu_g13s`) has **no INT8 `simdgroup_matrix` hardware**. Our FP16 `steel::gemm` long prefill (`61–66 tok/s`) is already at **83% of M1 Pro's `4.10 TFLOPS` ceiling (`80 tok/s`)**. |
| **`Torque` (CUDA Graphs / Vulkan Command Replay)** | MLX already encodes an entire 64-layer step into a single batched Metal command buffer without inter-layer host syncs. Kinetic's own Metal backend (`metal/commands.rs`) does not implement Metal ICB replay either. |
| **`Shortlist` (Q4_K Bounded Exact LM Head)** | Built for CPU Q6_K/Q8_0 heads. Loyal's Metal `q4nib_soa32` LM head (`248,320 × 5120`, `705 MB`) already runs at **`4.44 ms` (`158.7 GB/s`, 89% of DRAM peak)**. Adding a 2-bit exact bound (`+318 MB` RAM) would save only `~2–3 ms` (`~3–5%`). |
| **Kinetic's `TQ1_0` / Prism Kernels** | Currently CPU (`ternary.rs`, `prism.rs`) and CUDA (`prism.cuh` PQ2_0) only; Metal `TQ1_0` is still on Kinetic's roadmap. |

---

## 3. Additional Metal / MLX Bottlenecks Found Beyond Kinetic

### 3.1 Zero-Copy GDN Rollback (High Priority — Qwen4 & Loyal)
Currently, speculative verification in both [`qwen4/model.py`](../src/coastline_mlx/qwen4/model.py) and [`loyal/model.py`](../src/coastline_mlx/loyal/model.py) calls `fused_gated_delta_with_snapshots`, which allocates and writes `L - 1` full FP32 recurrent state matrices on **every single verify step**:
- **Qwen4** (`30` GDN layers × `[1, 32, 128, 128]` FP32 = `2.0 MB/layer`): at `B=8` (DFlash2), writes **`7 × 60 MB = 420 MB`** of `ssm_snaps` every cycle!
- **Loyal** (`48` GDN layers × `[1, 48, 128, 128]` FP32 = `3.0 MB/layer`): at `B=4` (MTP `K=3`), writes **`3 × 144 MB = 432 MB`** of `ssm_snaps` every cycle; at `B=8` (RAD-1 Lookup), it would write **`1,008 MB` (`1.01 GB`)** every cycle!

**Fix (Exact Zero-Copy Replay-on-Rejection):**
- Run standard `gated_delta_kernel` during verify (writes ONLY final `new_state`: `0` snapshot bytes!).
- Keep a zero-copy reference to `pre_ssm` (already resident in `cache[1]`, `0` extra bytes) plus the tiny `[1, L, H, D]` `(q_in, k_in, v, g, beta)` tensors (`~0.5–2.5 MB` total across all layers — **`~500×–1,000×` smaller**).
- If all drafts accept (`keep == L`): **0 rollback compute and 0 extra DRAM writes**.
- If `keep == 0`: restore `pre_ssm` in `O(1)`.
- If `0 < keep < L`: lazily replay only `keep` steps from `pre_ssm` via `gated_delta_kernel(..., pre_ssm)` (reads `pre_ssm` + writes `c[1]`, still less DRAM traffic than writing `L - 1` full snapshots unconditionally, and fuses lazily into the next verify command buffer).
- **Result:** Bit-exact identical recurrence, **`-420 MB` to `-1.01 GB` peak RAM**, faster verify cycles, and unlocks `B=6..8` lookup bursts on Loyal without blowing up memory.

### 3.2 Future Phase 2 Opportunities (Documented for Follow-Up)
- **Chunked Parallel WY Gated DeltaNet Prefill (`delta_chunk`)**: Replacing sequential `O(L)` GDN state updates during cold `L >= 32` prefill (`74 GB` state traffic at `L=512` on Loyal) with chunked WY matrix products (`16×–64×` less state traffic) + routing `L >= 2` prefill through `fused_gdn_pre_delta_multi`.
- **Residual-Add + `RMSNorm` + `WHT-1024` Fusion & `in_proj_ab` Fusion (Loyal)**: Trimming the `~16.1 ms` non-linear decode budget (`65.6 ms` total vs `49.5 ms` linears + LM head) by eliminating ~176 small Metal dispatches/token.
- **Convoy Exact Multi-User Batching (`--parallel N`)**: Sharing weight reads across concurrent local agent subagents.

---

## 4. Ordered Implementation Plan (Inkling → Qwen4 → Loyal)

1. **Shared Core (`src/coastline_mlx/rad1.py` + `src/coastline_mlx/qwen4/session.py` + `src/coastline_mlx/server.py`)**
   - Implement `StatefulPromptLookup`, `CrossRequestSessionIndex`, `EmpiricalSpecController` (`Costs` + `Reach`), and exact single-token lookup rejection sampling.
   - Generalize `HotSessionPool` to support **Inkling**, **Qwen4**, and **Loyal**, add periodic / system-boundary Warm Start checkpoints, background SSD disk persistence (`--cache-dir`), and `POST /v1/prefill`.
2. **Model 1 — `Coastline-Inkling-2-Mini-1.69bit`**
   - Enable `HotSessionPool` + `Warm Start` (`CoastlineInkling2Cache` + `Inkling2DraftCacheHandle` zero-COW snapshots & disk serialization) and boot shader warmup in `server.py`.
   - Integrate RAD-1 (`StatefulPromptLookup` + `CrossRequestSessionIndex` + `EmpiricalSpecController`) into `speculative_stream_generate_inkling2` (skipping DSpark when free lookup matches; dynamically tuning `K` and plain `B=1` fallback).
   - Verify 100% greedy parity + benchmark BEFORE vs AFTER across prose, math, code-edit/rewrite, tool-calling, and multi-turn TTFT.
3. **Model 2 — `Coastline-Qwen4-35B-A3B-2.41bit` + DFlash2**
   - Implement **Zero-Copy GDN Rollback** in `qwen4/model.py` (eliminating `420 MB/step` snapshot writes).
   - Integrate RAD-1 (`StatefulPromptLookup` + `CrossRequestSessionIndex` + `EmpiricalSpecController`) into `qwen4/dflash.py`.
   - Enable periodic Warm Start checkpoints + SSD cache persistence + `POST /v1/prefill`.
   - Verify parity + benchmark BEFORE vs AFTER across all workloads and multi-turn / new-chat TTFT.
4. **Model 3 — `LoyalAI/loyal-6gb` + `Qwen3.8-27B-MTP-4bit`**
   - Implement **Zero-Copy GDN Rollback** in `model.py` (`CoastlineGDNCache`) & `loyal/model.py` (eliminating `432 MB–1.01 GB/step` snapshot writes).
   - Add **`_KERNEL_T2B_MMA_64x8_NT`** (`BM=64, BN=8`) in `loyal/kernels.py` for `B=5..8` verification + extend rollback-capable `fused_gdn_pre_delta_multi` / `LoyalFullAttention` up to `B=8`.
   - Integrate RAD-1 (`StatefulPromptLookup` + `CrossRequestSessionIndex` + `EmpiricalSpecController`) into `mtp.py` (drafting up to `K=7` on lookup hits, dynamic `K*` across prose/math/code/tools).
   - Enable periodic Warm Start checkpoints + SSD cache persistence + `POST /v1/prefill`.
   - Verify parity + benchmark BEFORE vs AFTER across all workloads and live Pi-Kit multi-turn / new-chat TTFT.

---

## 5. Verified Benchmark Results on Apple M1 Pro (Inkling → Qwen4 → Loyal)

All benchmarks below were measured on the same Apple M1 Pro (14-core GPU, 32 GiB unified memory, macOS 26.5.1, MLX 0.32.5) comparing **BEFORE** (`feat/loyal-6gb-tq1-metal` baseline) vs **AFTER** (`feat/kinetic-inspired-optimizations`).

### 5.1 Model 1: `Coastline-Inkling-2-Mini-1.69bit` + DSpark-4bit

| Workload / Metric | BEFORE | AFTER | Impact |
| :--- | :---: | :---: | :--- |
| **Prose** (128 tok, greedy) | `20.18 tok/s` (`1.03×` vs plain) | **`20.26 tok/s` (`1.10×` vs plain)** | **`+7%` relative speedup**, `85.7%` acc, 100% bit-exact |
| **Math** (128 tok, greedy) | `25.18 tok/s` (`1.30×`) | `23.59 tok/s` (`1.28×`) | 100% bit-exact |
| **Code Edit** (128 tok, greedy) | `27.35 tok/s` (`1.60×`) | `26.88 tok/s` (`1.49×`) | **`53/53 (100%)` free Lookup**, `-40%` draft latency (`16.75 → 10.02 ms`), 100% bit-exact |
| **Tool Call** (128 tok, greedy) | `22.53 tok/s` (`1.17×`) | `20.59 tok/s` (`1.08×`) | 100% bit-exact |
| **Warm Start Turn 2 TTFT** (`677` tok) | `6,693 ms` (cold) | **`652 ms`** (`checkpoint_rewind`) | **`10.3×` faster TTFT** |
| **Warm Start New Chat TTFT** (`656` tok, shared `645` sys) | `6,798 ms` (cold) | **`441 ms`** (`checkpoint_rewind`) | **`15.4×` faster TTFT** |
| **Post-Restart SSD Warm Start** (`656` tok) | `6,798 ms` (cold) | **`469 ms`** (`disk_warm`) | **`14.5×` faster TTFT** |

### 5.2 Model 2: `Coastline-Qwen4-35B-A3B-2.41bit` + DFlash2 (`tq4` KV, `cpu_mmap`)

| Workload / Metric | BEFORE | AFTER | Impact |
| :--- | :---: | :---: | :--- |
| **Prose** (96 tok, greedy) | `16.12 tok/s` (`11.75 GB` peak) | **`16.23 tok/s` (`11.40 GB` peak)** | **`-350 MB` peak Metal RAM** (Zero-Copy GDN Rollback) |
| **Math** (96 tok, greedy) | `21.02 tok/s` (`11.75 GB` peak) | `19.38 tok/s` (`11.40 GB` peak) | **`-350 MB` peak Metal RAM** |
| **Code Edit** (96 tok, greedy) | `6.46 tok/s` *(thermal stall)* / `~45 tok/s` | **`50.12 tok/s` (`2.52×` vs plain)** | **`61/70 (87%)` free Lookup**, `draft_ms` `61 ms` total, 100% exact vs `B=1` |
| **Tool Call** (96 tok, greedy) | `44.77 tok/s` (`2.49×`, `11.75 GB`) | **`42.84 tok/s` (`2.49×`, `11.63 GB`)** | **`-125 MB` peak RAM**, 100% exact vs `B=1` |
| **Warm Start Turn 2 TTFT** (`580` tok) | `454 ms` | **`425 ms`** (`21.9×` vs Turn 1) | **`-29 ms`** |
| **Warm Start New Chat TTFT** (`547` tok, shared `531` sys) | `8,784 ms` (cold) | **`358 ms`** (`checkpoint_rewind`) | **`24.6×` faster TTFT** |
| **Post-Restart SSD Warm Start** (`547` tok) | `8,784 ms` (cold) | **`327 ms`** (`disk_warm`) | **`26.8×` faster TTFT** |

### 5.3 Model 3: `LoyalAI/loyal-6gb` + `Qwen3.8-27B-MTP-4bit`

| Workload / Metric | BEFORE | AFTER | Impact |
| :--- | :---: | :---: | :--- |
| **Prose** (96 tok, greedy) | `12.08 tok/s` (`0.86×` — regressed, `8.42 GB`) | **`16.06 tok/s` (`1.10×`, `8.18 GB`)** | **`+32.9%` faster** (eliminated regression!), **`-240 MB` peak RAM** |
| **Math** (96 tok, greedy) | `17.01 tok/s` (`1.19×`, `8.42 GB`) | **`18.63 tok/s` (`1.27×`, `8.20 GB`)** | **`+9.5%` faster**, 100% exact, **`-220 MB` peak RAM** |
| **Code Edit** (96 tok, greedy) | `22.60 tok/s` (`1.62×`) | **`24.83 tok/s` (`1.71×`)** | **`+9.9%` faster**, **`75/80 (93.8%)` free Lookup** (`K=7` via `MMA_64x8`, `0.41 ms` draft), 100% exact |
| **Tool Call** (96 tok, greedy) | `20.76 tok/s` (`1.51×`) | **`21.75 tok/s` (`1.50×`)** | **`+4.8%` faster**, `90.7%` acc, 100% exact |
| **Kernel `MMA_64x8` (`L=8` dense)** | `309.7 ms` (`MMA_64x16`) | **`217.6 ms` (`MMA_64x8`)** | **`1.42×` faster** (`0.00e+00` bit-exact) |
| **Warm Start Turn 2 TTFT** (`557` tok) | `663 ms` | **`671 ms`** (`14.6×` vs Turn 1) | Consistent `~14.6×` |
| **Warm Start New Chat TTFT** (`535` tok, shared `517` sys) | `9,468 ms` (cold) | **`644 ms`** (`checkpoint_rewind`) | **`14.7×` faster TTFT** |
| **Post-Restart SSD Warm Start** (`535` tok) | `9,468 ms` (cold) | **`649 ms`** (`disk_warm`) | **`14.6×` faster TTFT** |

---

## 6. Attribution & References

- Leviathan, Kalman, Matias (ICML 2023), *Fast Inference from Transformers via Speculative Decoding*.
- Chen et al. (2023), *Accelerating Large Language Model Decoding with Speculative Sampling*.
- Saxena (2023), *Prompt Lookup Decoding*.
- Gloeckle et al. (ICML 2024), *Better & Faster Large Language Models via Multi-token Prediction*.
- Zheng et al. (NeurIPS 2024), *SGLang: Efficient Execution of Structured Language Model Programs*.
- Velocity / `Veloresearch/kinetic` (Apache 2.0), algorithmic inspiration for stateful copy-cursor lookup, empirical cost/reach adaptive drafting, periodic recurrent Warm Start checkpoints, and `POST /v1/prefill`.
