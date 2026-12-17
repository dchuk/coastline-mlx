# Qwen4-35B-A3B on M1 Pro — architecture and optimization audit

**The largest remaining opportunity is target verification, followed by the shared dense projection infrastructure and prefill MoE scheduling.** I would redirect engineering effort toward those three areas immediately.

There are also several correctness issues worth fixing before calling the current implementation lossless, particularly a future-token dependency in sparse prefill, a subtler numerical dependency in speculative verification, and incomplete cache compatibility checks.

I inspected the checkout at `64f6558a777ecffd2090da65517dffd86a30c099`, both locally cached checkpoint headers, the installed MLX and MLX-LM packages, upstream MLX 0.32.5 Metal sources, and historical benchmark artifacts available alongside the repository.

**I ran no GPU benchmarks, executed no inference, and modified no files.** Performance projections below are analytical estimates and engineering targets.

Throughout this review, `Q/` means `src/coastline_mlx/qwen4/`, `K/` means `src/coastline_mlx/kernels/`, and `S/` means `src/coastline_mlx/`.

---

## 1. Executive findings

| Finding | Assessment |
|---|---|
| DFlash2 takes 291 ms per draft | Almost certainly a misinterpretation of cumulative telemetry |
| The shortlist expands a 49K × 2048 matrix | False on the active SoA small-batch path |
| G13 still launches six MoE phases with dummy barriers | False under the current automatic configuration |
| Verification is guaranteed identical to standalone greedy decoding | Unsupported. Several numerical paths differ |
| Sparse prefill is causal | **False for the opt-in tiled selection implementation** |
| TQ4 KV compression is 3.52× | Approximately right including indexing. Packed KV alone is 3.765× |
| Zero-copy GDN rollback eliminates rollback cost | It eliminates most snapshot storage. Replay still consumes bandwidth and compute |
| The fused prefill MoE is a single launch | Gate and Up share a launch. The complete routed operation remains a multi-kernel pipeline |
| 30 tok/s standalone is achievable | Credible, especially from the historical 25 tok/s result |
| 50 tok/s speculative is achievable | Already present in a favorable historical local result |
| 65 tok/s speculative is achievable | Credible on high-acceptance workloads after substantial verification improvements |
| 350 tok/s prefill is achievable | Plausible with several complementary improvements |
| 450 tok/s lossless prefill | Aggressive research target. I would not forecast it from the current evidence |

The existing work has addressed several unusually difficult problems correctly. In particular, I would preserve the G13 split-launch strategy, the zero-sync expert scheduling, the packed KV representation, and the decision to leave the previously losing kernels disabled.

The next phase should concentrate on **reducing the amount of work performed per accepted token**.

---

# 2. Checkpoint archaeology

## 2.1 Actual locally cached checkpoints

I read the safetensors headers directly, without loading tensor payloads into MLX.

| Checkpoint | Cached revision |
|---|---|
| `inductiveML/Coastline-Qwen4-35B-A3B-2.41bit` | `c7124d006b709f16f597796069eb2775c50cd160` |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` |

The target has a custom embedded manifest containing 414 dense quantized projections.

### Exact target tensor payload

All sizes below use decimal MB.

| Component | Bytes | MB |
|---|---:|---:|
| Routed MoE | 9,466,050,560 | 9,466.05 |
| GDN | 388,926,720 | 388.93 |
| LM head | 191,214,592 | 191.21 |
| HyperConnections | 136,667,648 | 136.67 |
| QSA | 129,018,880 | 129.02 |
| Token embedding | 127,644,672 | 127.64 |
| Shared experts | 48,578,560 | 48.58 |
| Routers | 41,943,040 | 41.94 |
| PLE | 8,016,152 | 8.02 |
| **Total** | **10,538,060,824** | **10,538.06** |

This reconciles extremely well with the reported 10.55 GB model footprint. There is no obvious missing gigabyte of permanently resident target weights.

The routed expert payload itself consists of:

- 9,395,240,960 bytes of packed weights.
- 62,914,560 bytes of row scales.
- 7,864,320 bytes of clustered lookup tables.
- 30,720 bytes of cluster IDs.

### Dense quantized projection inventory

| Logical weight shape | Count | Quantization |
|---|---:|---:|
| 512 × 2048 | 100 | 3-bit |
| 256 × 8192 | 81 | 3-bit |
| 8192 × 256 | 81 | 3-bit |
| 8192 × 2048 | 41 | 3-bit |
| 2048 × 4096 | 40 | 3-bit |
| 2048 × 512 | 40 | 3-bit |
| 4096 × 2048 | 30 | 3-bit |
| 2048 × 2048 | 1 | 3-bit |

The 162 HyperConnection matrices are particularly important. They account for nearly 40% of the dense quantized projection count.

## 2.2 Engram is a separate 11.52 GB model component

The cached Engram header contains exactly two tensors.

| Tensor | Shape | Payload |
|---|---|---:|
| `scales` FP16 | `[160003584, 4]` | 1,280,028,672 B |
| `q_packed` U8 | `[160003584, 4, 16]` | 10,240,229,376 B |
| **Total** | | **11,520,258,048 B** |

The `cpu_mmap` approach is therefore mapping a model component larger than the entire resident target.

That distinction matters enormously for memory accounting. A 10.55 GB MLX allocation figure says very little about the current number of resident Engram file-backed pages.

## 2.3 DFlash2 is smaller computationally than its memory footprint suggests

The actual configuration has:

- Five decoder layers.
- Hidden dimension 2048.
- Intermediate dimension 6144.
- Sixteen attention heads and two KV heads, dimension 128.
- Sliding window 2048.
- Block size eight.
- Target taps `[19, 23, 27, 31, 35]`.
- Rank-256 candidate selector.
- Sixteen candidates per proposal.
- Two-tap dynamic grouped convolutions.

The original safetensors payload is **790,317,568 bytes**.

After the repository's default affine Q8-G64 conversion, the calculated retained tensor payload is approximately **549,636,608 bytes**.

| Drafter component | Approximate retained size |
|---|---:|
| Q8 decoder projections | 250.68 MB |
| Q8 target feature FC | 22.28 MB |
| Two BF16 selector codebooks | 254.28 MB |
| BF16 convolution projections | 20.97 MB |
| Norms, base kernels and miscellaneous | 1.43 MB |
| **Total** | **549.64 MB** |

Relevant implementation locations are `Q/dflash.py:371–405`, `442–456`, `551–600`, and `834–925`.

**Nearly half of the drafter allocation consists of candidate codebooks.** Those codebooks are accessed sparsely. They are primarily a memory optimization opportunity.

---

# 3. Critical correctness review

## P0 — Sparse prefill violates prefix causality

**Location:** `Q/model.py:3241–3269`, especially `3255–3257`.

```python
tile_scores = mx.max(scores[:, l0:l1, :tile_blk_start], axis=1)
top_blk = mx.argpartition(
    -tile_scores, kth=eff_block_topk - 1, axis=-1
)[:, :eff_block_topk]
```

This chooses a common historical block set using scores from every query in a tile.

Consider a tile containing queries 2560 through 2623.

Changing token 2610 can change its indexer query, which can then change the selected historical blocks used by query 2560.

The causal SDPA mask prevents query 2560 from directly attending to token 2610. However, token 2610 has already influenced which historical keys query 2560 receives.

That is a genuine future-token dependency.

There is a second discrepancy. The implementation includes all local tile tokens, subject to causality, independently of whether their completed blocks would have survived the original per-query selection.

The reference selection logic at `Q/model.py:3104–3133` has different semantics.

### Why the existing test misses it

`tests/test_qwen4_prefill_accel.py:703–715` perturbs the suffix beginning at approximately 2600 but compares the prefix ending at 2560.

This skips exactly the interesting part of the tile.

### Fix

Preserve per-query top-block selection. A threadgroup may share the union of selected blocks for staging purposes, but every query must retain its own membership mask.

Alternatively, use separate sparse attention lists per query and exploit commonality opportunistically.

The regression test should compare all outputs before the perturbation, including the first forty positions of the affected tile. It should also test nonzero cache offsets and resumed prefill.

**Keep `COASTLINE_QSA_SPARSE_PREFILL=0` until corrected.** This is a correctness defect even when observed token parity happens to hold.

---

## P0 — Speculative verification has a subtler future-token numerical dependency

**Locations:** `Q/gemv.py:2149–2174`, `2237–2285`, `2309–2337`, `2395–2425`, `2469–2551`.

The small-batch MoE path groups all routed token-expert assignments across the verification block.

For an expert receiving one token:

```metal
float2 acc0 = float2(0.0f);
float2 acc1 = float2(0.0f);

// Independent partial accumulations

float2 as = acc0 + acc1;
float s = as.x + as.y;
```

For an expert receiving multiple tokens, the two accumulators instead represent different tokens:

```metal
float s0 = acc0.x + acc0.y;
float s1 = acc1.x + acc1.y;
```

The generated 3-bit bodies at lines 2310–2336 show the different FMA accumulation orders explicitly.

Consequently:

1. An early token routes to expert E.
2. A later speculative token also routes to E.
3. E switches from its singleton implementation to its paired implementation.
4. The earlier token's floating-point reduction order changes.

The same mathematical dot product can produce a different FP32 result.

This is distinct from ordinary differences between B=1 and B=8. **Two B=8 verification blocks with identical prefixes and different rejected suffixes can use different arithmetic for the identical prefix.**

I cannot quantify the frequency of resulting token changes without execution. The dependency exists structurally in the code.

It is particularly concerning because retained GDN states and KV entries are derived from those prefix activations. Rewinding the rejected suffix cannot undo a difference already introduced into the retained prefix.

### Fix

Generate singleton and paired implementations with the same per-token accumulation graph.

For example, maintain two `float2` accumulators per token in both variants. Alternatively standardize on a lower-register accumulation tree and use it consistently.

Add a suffix-independence test:

- Fix an anchor and the first three speculative tokens.
- Vary the remaining four proposals to deliberately change expert co-routing.
- Compare the retained logits, layer outputs and post-rewind recurrent states.
- Repeat around router ties and long-context QSA boundaries.

This is the first kernel correctness change I would make.

---

## P1 — The lossless greedy parity claim is too strong

The full-vocabulary verifier is the correct architectural choice. It prevents a reduced draft vocabulary from directly constraining target token selection.

However, the implementation contains multiple different numerical realizations of the target model.

| Operation | Standalone versus verification difference | Source |
|---|---|---|
| Router | Specialized FP32 accumulation versus native matrix multiplication followed by FP32 softmax | `Q/megakernel.py:1027–1078`, `1157–1178`; `Q/model.py:3666–3674` |
| Dense projections | Specialized GEMV versus padded small-batch half-input MMA | `Q/gemv.py:1321–1356`, `1377–1406` |
| Routed MoE | Different accumulation and combination kernels | `Q/megakernel.py:1592–1682`; `Q/gemv.py:2469–2551` |
| HyperConnections | Fused mixing, residual and gating versus intermediate BF16 tensors | `Q/model.py:925–967`; `Q/megakernel.py:2004–2017`, `2290–2297` |
| GDN | Specialized single-token recurrence versus packed multi-token recurrence | `Q/megakernel.py:2548–2560`; `Q/model.py:2782–2880` |
| Attention | Split count and quantized attention implementation depend on query shape | `Q/tq4.py:600–620`, `889–929` |
| Prefill | FP16 dense projections and router versus BF16 baseline | `Q/model.py:3687–3699`; `Q/gemv.py:1396–1407` |

The consequence is especially important for MoE. A small numerical difference near the eighth and ninth router positions can change an entire expert assignment.

There is corroborating historical evidence in the adjacent benchmark artifact `../kinetic-opt-bench/qwen4_after2.json:12–13,68–69`. Two workloads have `exact_parity_vs_b1=false`, with first differences at indices four and five.

Those results belong to an older configuration. They do not establish that HEAD still produces those exact differences. They do establish that parity failures deserve explicit regression coverage.

I would distinguish three claims in release notes:

1. Full-vocabulary target verification.
2. Identical greedy outputs on a specified regression corpus.
3. Bitwise-equivalent target execution for arbitrary batching and speculative suffixes.

The current evidence supports the first claim and some instances of the second. The third remains unproven.

---

## P1 — TQ4 state round-tripping loses the logical cache offset

**Location:** `Q/tq4.py:698–735`.

The getter returns four backing arrays:

```python
return (self.k_codes, self.k_scales, self.v_codes, self.v_scales)
```

The corresponding setter reconstructs the offset using:

```python
self.offset = int(k_codes.shape[2])
```

The backing arrays are capacity-managed.

A cache containing 300 valid tokens in a 512-token allocation will therefore become a 512-token cache after a generic state round-trip.

Rejected speculative entries can also remain in unused backing storage.

The existing five-element setter supports an explicit offset, making this relatively straightforward to repair.

**Fix:** return logical-length slices in the four-array representation, or standardize on an explicit offset-bearing representation.

The dedicated warm-cache serializer already handles offsets separately at `S/warm_cache.py:171,437`. This narrows the current exposure to generic state consumers and future integrations.

---

## P1 — WarmDiskCache can silently reuse incompatible model states

**Location:** `S/warm_cache.py:38–68`, integration at `S/server.py:579`.

The fingerprint covers model ID, class, selected dimensions and quantization settings.

It omits several settings that change the generated state:

- Actual checkpoint revision or immutable weight identity.
- Engram table revision.
- Resolved FP16 prefill mode.
- Prefill MoE top-k override.
- Sparse QSA prefill and effective budget.
- Relevant recurrence or attention implementation versions.
- Cache representation semantics version.

This creates a particularly bad scenario:

1. Run top-4 approximate prefill.
2. Persist its state.
3. Restart with normal top-8 prefill.
4. Resume the old top-4 state under the same fingerprint.

The server now silently serves an approximate prefix despite the approximation being disabled.

### Fix

Add a compact semantic fingerprint containing immutable checkpoint identities and the resolved settings that affect computed values.

There is no need to hash 22 GB of tensor payloads on startup. The Hugging Face revision, manifest identity and an explicit cache schema version are sufficient for normal immutable snapshots.

---

## P1 — Warm cache writers retain memory across idle periods and model unloads

**Locations:** `S/warm_cache.py:527–557`, `607–653`, `655–687`, `774–778`; `S/server.py:964–989`.

The writer loop holds the previous `item` and `tensors` local variables while blocking on the following `queue.get()`.

That means a completed cache save can continue retaining its tensors indefinitely during an idle period.

There is also a lifetime problem:

- The daemon thread owns a bound method.
- The bound method retains `WarmDiskCache`.
- Flushing the queue does not terminate the thread.
- Model eviction can leave old cache instances and writers alive.

The default queue allows sixteen pending entries, and `save_async()` serializes and evaluates tensors before discovering whether the queue is full.

A large queue of distinct recurrent snapshots alone can account for approximately one additional gigabyte.

### Fix

1. Release `item` and `tensors` in `finally`.
2. Implement an explicit writer shutdown using the already-supported sentinel.
3. Call shutdown during model unload.
4. Reserve queue capacity before serializing.
5. Limit pending snapshot bytes, preferably to one or two large writes on memory-constrained systems.

This is a high-confidence, lossless memory improvement.

---

## P1 — GPU-side PLE history can be stale after disk restoration

**Locations:** `Q/model.py:2574–2581`; `S/warm_cache.py:215–225`, `339–347`, `501–510`.

The GPU Engram path can maintain authoritative n-gram history in `ngram_ctx_mx` while marking the CPU copy dirty.

The disk serialization path stores the CPU representation and restores it as clean.

That can serialize stale token history after GPU-only updates.

The automatic 32 GB configuration uses `cpu_mmap`, limiting exposure on the requested machine. Explicit `metal_nocopy` usage and larger machines remain affected.

The simplest repair is to reconstruct the short n-gram history from the known committed token sequence when serializing a checkpoint.

---

## P1 — TQ4 prefill depends on chunk boundaries

**Location:** `Q/tq4.py:889–929`.

The first sufficiently large prefill chunk can attend directly to raw, unquantized K/V.

Subsequent chunks call `fetch_unpacked()` and attend to reconstructed quantized K/V, including the new chunk.

Therefore identical prompts partitioned differently can produce different hidden states.

This matters because several entry points choose chunk boundaries differently:

- `Q/dflash.py:1912–1972`.
- `S/mtp.py:2051–2085`.
- `S/server.py:897–904,1301–1338`.

Checkpoint boundaries can change which numerical path runs as well.

I would document a canonical prefill policy and use it consistently for standalone, speculative and server execution.

A stronger long-term design is an attention kernel that explicitly distinguishes historical packed KV and current raw KV, with a documented numerical policy.

---

## Other correctness and robustness findings

| Severity | Finding | Source and remediation |
|---|---|---|
| P1 | Presence penalty is accepted by the server but omitted from the Qwen4 DFlash generation call | `S/server.py:1506–1527,1556–1569`. Route requests requiring an unsupported processor to standalone generation or apply it to the target distribution at each tentative prefix |
| P1 | An arbitrary attention mask can be replaced by the QSA mask once the index budget is exceeded | `Q/model.py:3416,3458`; `Q/tq4.py:895–913`. Intersect supported masks or reject unsupported combinations |
| P2 | The sampling uniform is capped at `0.999999`, introducing a small mismatch with the reported proposal distribution | `Q/dflash.py:794–803,1617`. Use a mathematically consistent uniform interval and CDF fallback |
| P2 | A nonzero prefix can be supplied without a matching target cache, and a ring already ahead of the prefix is insufficiently guarded | `Q/dflash.py:1841–1854`. Validate target offsets and ring position before resuming |
| P2 | The QSA fallback without `idx_cache` cannot reconstruct historical pooled keys from only the current inputs | `Q/model.py:3051–3056`. Require a matching index cache for nonzero historical offsets |
| P2 | FP16 safety helpers offer incomplete protection against overflow after projection and in basis conversions | `Q/gemv.py:40–44,1396–1407`; `Q/basis.py:280–285,322`. Validate extreme activation ranges and preserve FP32 where the scale is applied late |
| P2 | Negative or out-of-vocabulary IDs should be rejected before unsigned Metal embedding indexing | `Q/decode.py:901–906,938`. Validate untrusted IDs at the public ingress |
| P2 | Failed GPU detection can select the persistent path on an unknown device | `Q/_device.py:15–22`; `Q/megakernel.py:990–1003`. Fail safely to split execution when architecture detection fails |

### What appears sound

I did not find evidence of a general rollback aliasing disaster in the normal generation flow.

Specifically:

- `Q/model.py:2983–3049` validates the indexer's pooled, pending and partial lengths against KV offsets.
- `Q/model.py:4266–4314` reconstructs retained GDN and QSA state after partial acceptance.
- `Q/session.py:172–252,337–396` preserves recurrent state and ring lineage while using logical offsets for attention storage.
- `Q/model.py:4425–4436,4463–4619` saves and restores the relevant asynchronous PLE history on the gather failure path.
- `Q/dflash.py:2295–2394` correctly distinguishes emitted tokens from tokens already consumed by the target.

Two limitations remain.

First, an offset-only attention snapshot is valid on its original append-only lineage. It cannot safely act as an arbitrary immutable fork after the underlying storage has been overwritten by another branch.

Second, the asynchronous PLE exception handling does not make the entire model forward transactional. An exception after later layers have mutated the cache should invalidate that generation's working state.

---

# 4. M1 Pro roofline

I use the requested ceilings of 200 GB/s and 4.6 TFLOPS FP16.

The corresponding idealized crossover is:

\[
I_{\mathrm{ridge}} = \frac{4.6\cdot10^{12}}{200\cdot10^9}
=23\ \mathrm{FLOP/byte}
\]

The FP16 ceiling is generous for this codebase. Custom quantized kernels also perform integer extraction, bit alignment, shuffle operations, lookup-table accesses, FP32 accumulation and synchronization.

The exact checkpoint payload and logical operations can be calculated statically. Actual DRAM transactions, cache hit rates, compiled register occupancy and CPU-to-GPU gaps require profiling. I distinguish those quantities below.

## 4.1 Standalone B=1 decode

### Active target weights

One selected routed expert contains:

| Projection | Packed bytes |
|---|---:|
| Gate, 512 × 2048 × 2 bits | 262,144 |
| Up, 512 × 2048 × 2 bits | 262,144 |
| Down, 2048 × 512 × 3 bits | 393,216 |
| Row scales | 6,144 |
| **Total per expert** | **923,648** |

Eight routed experts across forty layers require:

\[
40\times8\times923648
=\mathbf{295,567,360\ bytes}
\]

The remaining non-embedding, non-routed target tensors total 944,365,592 bytes.

| Component | Logical weight bytes/token |
|---|---:|
| GDN projections and raw parameters | 388.93 MB |
| Routed experts | 295.57 MB |
| LM head | 191.21 MB |
| HyperConnections | 136.67 MB |
| QSA | 129.02 MB |
| Shared experts | 48.58 MB |
| Routers | 41.94 MB |
| PLE | 8.02 MB |
| **Active weight payload** | **1,239.93 MB** |

This is an upper estimate of unique active non-routed tensor bytes because some parameters are conditionally accessed. For example, below the QSA threshold the indexer's query projection is skipped, removing about 20.97 MB.

Expert LUT traffic is additional and depends on clustering and cache reuse.

The embedding reads one row, not its entire 127.64 MB table.

### Recurrent state

Thirty GDN layers, each with 32 value heads and a 128 × 128 FP32 state:

\[
30\times32\times128^2\times4
=\mathbf{62,914,560\ bytes}
\]

A full read and write costs **125.83 MB per decode token**.

At peak memory bandwidth that is 0.629 ms.

The recurrence also includes state decay, key-state dot products, rank-one updates and output projection against the query.

### QSA KV traffic

Each QSA layer has two KV heads of dimension 256.

For each historical token, each layer stores:

- 512 four-bit K values and 512 four-bit V values.
- Sixteen FP16 scales across K and V.

That is 544 bytes per layer, or 5,440 bytes across ten layers.

The default QSA budget covers approximately 2048 selected historical tokens.

\[
5440\times2048=\mathbf{11.14\ MB}
\]

The pooled indexer adds approximately 640 bytes per historical token across all layers.

| Context | Packed KV storage | Pooled index storage | Combined |
|---:|---:|---:|---:|
| 2K | 11.14 MB | 1.31 MB | 12.45 MB |
| 4K | 22.28 MB | 2.62 MB | 24.90 MB |
| 8K | 44.56 MB | 5.24 MB | 49.81 MB |
| 16K | 89.13 MB | 10.49 MB | 99.61 MB |
| 32K | 178.26 MB | 20.97 MB | 199.23 MB |
| 128K | 713.03 MB | 83.89 MB | 796.92 MB |

The raw BF16 KV representation would require 20,480 bytes per token.

- Packed KV compression is **3.765×**.
- Including the pooled index, the combined improvement over raw BF16 KV without indexing is approximately **3.37×**.
- Comparing indexed BF16 and indexed TQ4 gives approximately **3.47×**.

The existing TQ4 strategy is highly worthwhile. Further KV compression is a low priority for 2K–16K contexts.

### Logical FLOPs

I count a multiply-add as two FLOPs and exclude basis transforms, nonlinearities, softmax, bit manipulation and indexing from the dense-equivalent count.

| Component | GFLOPs/token |
|---|---:|
| GDN projections and convolution | 2.023 |
| Routed/shared MoE and routers | 2.307 |
| HC mixers and injection | 0.685 |
| QSA projections | 0.571 |
| PLE projections | 0.042 |
| GDN recurrence estimate | 0.110 |
| Full target LM head | 1.017 |
| QSA attention at 2048 selected tokens | 0.336 |
| Approximate indexer scoring at 2K | 0.005 |
| **Total** | **7.10 GFLOPs** |

The compute floor is approximately **1.54 ms**.

The useful-payload bandwidth floor, including active weights, one state read/write and packed selected KV, is approximately:

\[
\frac{1.377\ \mathrm{GB}}{200\ \mathrm{GB/s}}
=\mathbf{6.88\ ms}
\]

That gives an idealized bandwidth roofline around 145 tok/s.

This is not a realistic forecast. It identifies how far removed this architecture is from a straightforward streaming GEMV workload.

| Observed rate | Time/token | Useful-payload bandwidth | Effective dense-equivalent compute |
|---:|---:|---:|---:|
| 15.8 tok/s | 63.29 ms | 21.8 GB/s | 112 GFLOPS |
| 25.0 tok/s | 40.00 ms | 34.4 GB/s | 177 GFLOPS |
| 30.0 tok/s | 33.33 ms | 41.3 GB/s | 213 GFLOPS |
| 35.0 tok/s | 28.57 ms | 48.2 GB/s | 249 GFLOPS |

The GPU is probably spending considerable time on repeated internal data movement and instruction sequences that these useful-payload figures exclude.

It would be incorrect to conclude from 34 GB/s useful bandwidth that 166 GB/s of sustainable DRAM bandwidth is necessarily idle.

---

# 5. The actual G13 MoE pipeline

## The current default already removed the dummy barriers

`Q/megakernel.py:990–1018` resolves the automatic G13 mode to `split_v2`.

That path at `1592–1682` has five launches.

| Phase | Operation | Threadgroups/layer |
|---|---|---:|
| K0 | Router projection and shared gate | 32 |
| K1 | Top-8 selection and fused Gate/Up | 144 |
| K2 | Basis transforms and SwiGLU | 9 |
| K3 | Down projection | 576 |
| K4 | Combination, HC injection, optional next HC prologue | 1 |
| **Total** | | **762** |

With the HC prologue providing the rotated input:

- 200 MoE launches per generated token.
- 30,480 MoE threadgroups.
- 130,120 bytes of explicit intermediate outputs per layer.
- 5.205 MB of intermediate writes across forty layers.
- Approximately 10.41 MB for a single write/read traversal of those intermediates.

The older explicit `split` path at `Q/megakernel.py:930–987` does retain the six launches and dummy barrier arrays.

Its 200 dummy `uint32[4096]` output shapes account for 3.28 MB per token in aggregate allocation shapes. This does not imply 3.28 MB of actual DRAM transactions.

**Deleting those dummy arrays is already accomplished by the current default.**

## The expensive part is repeated quantized decoding

The Gate/Up and Down phases stage an 8 KiB LUT per active threadgroup.

A logical staging count for the current configuration is:

\[
(144+576)\times8192\times40
=\mathbf{235.93\ MB/token}
\]

Much of the original LUT source can be cached. The staging operations, barriers and threadgroup-memory traffic still exist.

Other important observations:

- K1 recomputes router selection across routed threadgroups.
- K3 has 576 TGs for just nine 2048 × 512 projections.
- K2 has only nine TGs, which cannot occupy all fourteen GPU cores.
- K4 has one TG.
- The fused HC prologue uses a larger scratch arrangement than the generic 8 KB description suggests. See `Q/megakernel.py:2140–2149,2260–2268`.

The earlier experiments documented in `../opt-qwen4/PLAN.md:188–190,231–248,255–264` already tested several superficial variants, including extra router selection work split into its own launch, larger Down threadgroups and different packing choices.

I would not repeat those experiments unchanged.

### A materially different B=1 approach

Develop a register-oriented 3-bit Down kernel with these characteristics:

1. Decode multiple output rows per cooperating lane group.
2. Retain the packed code stream and previous-lane words across those rows.
3. Reuse activation fragments.
4. Benchmark LUT access through device cache versus staged chunks.
5. Keep the same per-output accumulation order wherever possible.
6. Avoid expanding the TG allocation beyond the specified G13 occupancy threshold.

The important distinction is reducing the work per decoded weight. Simply increasing the number of SIMD groups per TG leaves most of the existing decode instructions intact.

---

# 6. Dispatch overhead is still substantial

From the active source branches, an approximate custom-kernel inventory for standalone decoding is:

| Family | Approximate launches/token |
|---|---:|
| Split-v2 MoE | 200 |
| HC projection and basis pipeline | 325 |
| Attention-to-MLP HC boundaries | 40 |
| GDN specialized operations | 270 |
| Long-context QSA operations | 130 |
| **Subtotal** | **965** |

This excludes several native MLX operations, the final head and argmax, PLE handling, shape-dependent indexer operations and miscellaneous casts.

The exact encoded dispatch count requires a Metal trace. The static count establishes that the architecture is still close to a thousand custom operations per token.

MLX 0.32.5's Metal backend defaults to a 40-operation and 40 MB command-buffer limit for the base/Pro architecture suffix. It also tracks buffer dependencies between encoders. See [MLX Metal device implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/device.cpp#L640-L669) and [encoder dependency handling](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/device.cpp#L354-L420).

Therefore:

- One `mx.eval` can produce many command buffers.
- A lazy graph does not eliminate dispatch costs.
- Kernel fusion has value beyond reducing memory traffic.
- Increasing the global command-buffer limit can negatively alter scheduling and live memory.

Your measured regression with `MLX_MAX_OPS_PER_BUFFER=400` is consistent with this architecture. Keep it scoped to Inkling as currently implemented in `S/cli.py:18–23`.

---

# 7. DFlash2 — the 291 ms mystery

## 7.1 The timing appears to be cumulative

This is the most important correction in the entire review.

`Q/dflash.py:2200–2222` contains:

```python
draft_elapsed = time.perf_counter() - t_step0
stats.draft_ms += draft_elapsed * 1000.0
```

The increment occurs only for neural proposals.

`Q/dflash.py:2267–2276` increments the cycle and lookup counters separately.

Therefore the appropriate calculation is:

```python
neural_cycles = stats.dflash_cycles - stats.lookup_cycles

mean_neural_draft_ms = (
    stats.draft_ms / neural_cycles
    if neural_cycles else 0.0
)
```

The 291 ms figure appears in commit `899e6c0` in the context of a 128-token generation benchmark. I did not find its original raw cycle breakdown.

### Why 291 ms per draft is inconsistent with the reported performance

The actual configuration supports at most eight tokens per verification cycle, including the anchor.

`Q/dflash.py:173–195` validates a maximum block size of eight.

Even assuming eight emitted tokens every cycle and a completely free target verifier:

\[
8/0.291=27.49\ \mathrm{tok/s}
\]

A 291 ms neural proposal on every cycle cannot explain sustained neural-only throughput of 27.8–39.4 tok/s.

Lookup-only cycles could improve the mixed average, so this mathematical observation alone is not definitive. The cumulative counter implementation is much stronger evidence.

If the 291 ms covers sixteen neural draft calls:

\[
291/16=\mathbf{18.19\ ms/call}
\]

That is entirely believable for this architecture.

## 7.2 Historical local measurements support this interpretation

The existing `../kinetic-opt-bench/qwen4_after2.json:118–167` contains a particularly informative code-edit run.

| Counter | Recorded value |
|---|---:|
| Generated tokens | 96 |
| Speculative throughput | 50.12 tok/s |
| DFlash cycles | 13 |
| Lookup cycles | 10 |
| Neural cycles | 3 |
| Total drafted tokens | 91 |
| Accepted draft tokens | 82 |
| `draft_ms` | 60.99 |
| `verify_ms` | 1,825.32 |

This gives:

- **20.33 ms per neural proposal.**
- **140.41 ms per target verification.**
- 7.308 emitted tokens per cycle.

Another historical workload at lines 174–223 gives approximately 21.7 ms per neural proposal and 138.5 ms per verification cycle, with mixed widths.

These artifacts use an older software configuration, including the previous split mode in `../kinetic-opt-bench/bench_qwen4.py:107,129–164`. They are useful evidence about telemetry and historical feasibility.

**Your requested sub-50–80 ms draft target was probably already exceeded by a substantial margin.**

## 7.3 The existing measurements have attribution problems

There are four additional issues:

1. `verify_ms` includes standalone fallback steps at `Q/dflash.py:2154–2167`.
2. `rollback_ms` can measure lazy graph construction while subsequent operations pay the actual GPU execution cost.
3. Lazy target-tap projection and ring updates can be charged to the following neural proposal.
4. `prompt_tps` uses the entire prompt length even when much of it came from a saved prefix. See `Q/dflash.py:1438–1466,1859–1864`.

`S/cli.py:919–942` should expose enough raw counters to interpret these numbers without reconstructing them from an external harness.

I would record separate accumulators for neural proposal, lookup proposal, target verification by width, L1 target steps, accepted-prefix replay, and actual uncached prompt tokens.

This is a small telemetry correction. A custom profiling framework is unnecessary.

---

# 8. DFlash2 draft roofline

## 8.1 The shortlist is already a fused compressed Metal matrix multiply

`Q/dflash.py:1144–1155` calls `forward_shortlist()` with seven proposal hidden states.

`Q/model.py:778–811` then:

1. Applies the right basis.
2. Converts the activation rows to FP16.
3. Pads seven rows to eight.
4. Dispatches the dedicated packed SoA shortlist kernel.
5. Writes only the actual proposal logits.

The kernel body is at `Q/model.py:489–602`.

The full 49,152-row shortlist requires:

\[
49152\times2048\times3/8
=\mathbf{37,748,736\ bytes}
\]

A dense FP16 expansion would require 201,326,592 bytes.

**That 201 MB expansion does not occur in the normal seven-row SoA path.**

The base shortlist uses 3,072 sixteen-row tiles, grouped into 768 TGs. Dynamic extension adds 12,288 packed bytes per additional tile.

The arithmetic is:

- 1.409 GFLOPs for seven useful rows.
- 1.611 GFLOPs for the padded eight-row matrix.

At the supplied hardware ceilings, its standalone ideal compute floor is 0.35 ms and its packed-read floor is 0.19 ms.

The real kernel will take longer because of codebook extraction and MMA scheduling. There is no credible static basis for assigning it 200 ms per proposal.

The existing design is fundamentally correct.

## 8.2 Actual draft work

| Component | Logical parameter reads | Arithmetic |
|---|---:|---:|
| Five Q8 decoder layers | 250.68 MB | 3.775 GFLOPs |
| Ten dynamic convolution projections | 20.97 MB | 0.168 GFLOPs |
| Target tap FC and context KV updates | 27.85 MB | 0.0524 GFLOPs per retained context token |
| 49K shortlist | 37.75 MB | 1.409 useful GFLOPs |
| Attention at full window | Up to 10.49 MB of unique KV | 0.671 GFLOPs |
| Selector codebook gathers | Approximately 0.115 MB | Small |

Including context updates and padded projection arithmetic, a typical neural block represents roughly **6–6.7 GFLOPs** and approximately **350 MB of unique logical reads**, before temporary traffic.

That implies an idealized bandwidth floor of approximately 1.75 ms and a compute floor around 1.4 ms.

A measured 18–22 ms neural block is plausible given the many small operations.

## 8.3 MLX already provides an appropriate Q8 small-matrix path

`Q/dflash.py:371–405` invokes `mx.quantized_matmul()`.

MLX 0.32.5 has a non-NAX affine quantized MMA path eligible from three activation rows on older architectures, with alignment and matrix-size constraints.

For M1 Pro, sufficiently large aligned Q8 projections such as the Query, Output, Gate/Up, Down and target FC projections qualify. The smaller KV projection does not meet the same size threshold.

See [MLX quantized matrix dispatch](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/quantized.cpp#L592-L644) and [quantized execution selection](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/quantized.cpp#L2081-L2097).

This makes replacing every Q8 projection with a hand-written dequantize-and-multiply kernel a questionable first investment.

## 8.4 The most obvious remaining draft inefficiency is candidate selection

`Q/dflash.py:885–925` converts the logits to FP32 and invokes:

```python
mx.argpartition(-logits_f32, kth=k - 1, axis=-1)
```

**MLX 0.32.5's Metal `ArgPartition` uses the sorting implementation.** See [MLX Metal sort and partition](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/sort.cpp#L265-L329).

For the base shortlist, the operation begins with 24 blocks of 2048 elements per proposal row before merging. The full vocabulary requires 122 such blocks.

That is a lot of work to retain sixteen candidates.

The implementation subsequently gathers the codebooks, evaluates pairwise scores, synchronizes, transfers candidate data to Python and sorts again for deterministic ordering.

### Recommended replacement

Extend the design of `K/parallel_argmax.py:37–58,244–262` to a two-stage top-16 reduction:

- Compute local top-16 values and IDs for disjoint vocabulary segments.
- Merge the local candidates into the global top-16.
- Preserve the original shortlist-row tie-breaking semantics before mapping IDs back to vocabulary space.
- Apply any final deterministic candidate ordering required by the CPU selector.
- Keep the existing CPU lattice initially.

This has broader applicability to sampled target generation at `Q/dflash.py:1696–1711` and `S/rad1.py:946`.

I would estimate a **5–20% neural draft latency opportunity**, with considerable uncertainty. Its effect on end-to-end throughput will usually be much smaller.

## 8.5 Ring management

`Q/dflash.py:1050–1104` constructs updated context K/V using concatenation and trimming.

At maximum occupancy, the ring contains:

\[
5\times2040\times2\times2\times128\times2
=\mathbf{10,444,800\ bytes}
\]

The subsequent layer attention also constructs context-plus-self representations.

Two full-window concatenations can therefore create around 42 MB of aggregate logical read/write movement each neural cycle.

That is worth improving, especially for cache lifetime and allocator churn.

A genuine circular buffer would complicate immutable session snapshots. I would first use a two-segment attention interface or an append buffer with occasional compaction, preserving snapshot ownership.

It is unlikely to be the primary bottleneck.

---

# 9. Target B=8 verification is where the large speedups live

## 9.1 Expert reuse determines the traffic

For B=8, each layer has 64 routed assignments.

Let:

- \(U\) be the average number of distinct experts per layer.
- \(c_e\) be the assignment count for expert \(e\).
- \(P=\sum_e\lceil c_e/2\rceil\) be the number of paired weight traversals in the current small-batch implementation.

The unique routed payload is:

\[
40U\times923648
\]

The actual instruction-level packed traversal more closely follows \(P\), because the paired kernel loops over token pairs.

| Distinct experts/layer | Unique routed weights | Total with dense target weights, state R/W and eight selected KV traversals | Ideal BW floor |
|---:|---:|---:|---:|
| 32 | 1.182 GB | 2.342 GB | 11.71 ms |
| 40 | 1.478 GB | 2.637 GB | 13.19 ms |
| 48 | 1.773 GB | 2.933 GB | 14.66 ms |
| 56 | 2.069 GB | 3.228 GB | 16.14 ms |
| 64 | 2.365 GB | 3.524 GB | 17.62 ms |

A uniformly random top-8 router would yield approximately 57 distinct experts across eight tokens. Real speculative sequences can have considerably more overlap.

The useful arithmetic for full-width verification is approximately:

\[
8\times7.097=\mathbf{56.77\ GFLOPs}
\]

Compute floor:

\[
56.77/4.6=\mathbf{12.34\ ms}
\]

For a historical 140 ms verification, both idealized limits are nearly an order of magnitude lower.

This is the region with the highest remaining leverage.

## 9.2 The B=8 routed MoE kernel has substantial repeated staging

`Q/gemv.py:2469–2551` performs:

1. GPU bucketing.
2. Combined Gate/Up projection.
3. Fused RHT–SwiGLU–RHT.
4. Down projection.
5. Weighted reduction.

There is no CPU expert-count synchronization. Preserve that.

The current TG geometry yields:

- Eight Gate TGs per active expert.
- Eight Up TGs per active expert.
- Sixty-four Down TGs per active expert.

That is eighty LUT stagings per distinct expert.

At forty distinct experts per layer:

\[
40\times40\times80\times8192
=\mathbf{1.049\ GB}
\]

This is logical LUT staging across a verification pass, before considering cache hits.

The fixed dispatch grid also reserves 64 expert slots. At forty live experts, 37.5% of those expert slots immediately exit.

The more serious limitation is the inner loop:

```metal
for (uint bo = 0u; bo < t_len; bo += 2u)
```

An expert receiving six tokens decodes its packed weights three times.

### Recommended architecture

Keep the existing GPU bucketing. Add specialized variants based on actual bucket occupancy:

| Tokens assigned to expert | Kernel |
|---|---|
| 1 | Current-style GEMV with canonical reduction |
| 2 | Paired GEMV |
| 3–4 | Four-row reuse kernel |
| 5–8 | Small packed matrix kernel |

The essential optimization is to reuse the decoded fragments across multiple activation rows.

Use a GPU-generated worklist with separate entry points or a limited number of uniform branches. Avoid a monolithic kernel whose worst-case register footprint applies to every singleton.

Instrument \(U\), \(P\) and the bucket-size histogram before selecting the variants.

**Estimated opportunity:** 15–35% reduction in routed verification time on workloads with substantial expert overlap. Smaller gains are likely on diffuse routing.

## 9.3 B=8 HyperConnections deserve a dedicated path

The B=1 path already contains extensive fusion. B=8 falls into the more generic implementation at `Q/model.py:956–967,4174–4183`.

For each of the 81 HC mixers, the implementation involves:

- Normalization of 8192 elements.
- Right basis transform.
- 8192→256 projection.
- Additional basis transforms and nonlinear operations.
- 256→8192 projection.
- Sigmoid and four-stream mixing.
- Injection-weight computation where applicable.

The HC arithmetic is 5.48 GFLOPs per B=8 block.

The real issue is the highly fragmented execution of relatively skinny matrices.

### Proposed modification

Implement an HC small-batch pipeline specialized for 2–8 rows:

- Fuse normalization and the initial basis for all rows.
- Fuse the 256-wide intermediate activation and basis changes.
- Fuse the final inverse basis, sigmoid, multiply, four-stream reduction and optional residual injection.
- Reuse the existing compressed projection storage.
- Preserve existing BF16 rounding points for an exact execution mode.

`Q/model.py`, `Q/basis.py`, `Q/megakernel.py` and `Q/gemv.py` are the natural implementation locations.

This is a better candidate for significant gains than further standalone argmax optimization.

## 9.4 TQ4 multi-query sharing has a limited but real opportunity

`Q/tq4.py:269–277,324–359,600–657` groups GQA heads and partitions historical blocks.

It already benefits from grouped-query reuse. It does not fully share the packed KV traversal across different speculative query positions.

At a 2048-token budget:

- Single query's packed KV payload is approximately 11.14 MB.
- Eight independent traversals are approximately 89.13 MB.

The maximum unique-payload saving from perfect sharing is approximately 78 MB, equivalent to 0.39 ms at peak DRAM bandwidth.

The reduction in repeated unpacking and softmax setup could contribute more than the pure bandwidth saving.

There is a complication. Beyond the QSA threshold, each query has a different selected historical block set.

I would implement two variants:

- Short context, shared KV traversal for two or four speculative queries.
- Long context, shared staging for overlapping selected blocks with per-query inclusion.

The existing eight-way split also creates 132,096 bytes of partial FP32 outputs per query per layer before reduction.

Study that workspace and reduction cost together.

**Priority:** medium. Significant gains from this kernel alone are unlikely to explain a move from 40 to 65 tok/s.

## 9.5 GDN rollback is memory-efficient, but replay is not free

`Q/model.py:2843–2850,2881–2895`, `Q/fused.py:651–686` and `K/gdn_deferred.py:387–423` retain the pre-verification state and replay arguments.

Eight complete per-token FP32 snapshots would require:

\[
8\times62.915=\mathbf{503.32\ MB}
\]

The current design avoids most of this allocation. The measured 350 MB peak reduction is entirely plausible.

A partial rejection can still require another state read/write traversal of approximately 125.83 MB, plus recurrence computation.

The current implementation uses the available recurrence machinery to reproduce the state. A specialized state-only replay could omit unnecessary output calculations and query handling.

I would pursue that only after establishing the actual frequency and timing of partial rejections.

Your previous deferred-GDN regression is an excellent reason to avoid wholesale deferred execution on G13.

---

# 10. What does it take to reach 50–65 tok/s?

The useful equation is:

\[
\mathrm{TPS}=
\frac{\mathbb{E}[\text{emitted tokens}]}
{\mathbb{E}[T_{\mathrm{verify}}+T_{\mathrm{draft}}+
T_{\mathrm{rollback}}+T_{\mathrm{other}}]}
\]

Assume 20 ms neural drafting and 4 ms other overhead.

| Mean emitted/cycle | Verify budget for 50 tok/s | Verify budget for 65 tok/s |
|---:|---:|---:|
| 4.0 | 56 ms | 37.5 ms |
| 5.0 | 76 ms | 52.9 ms |
| 6.0 | 96 ms | 68.3 ms |
| 7.0 | 116 ms | 83.7 ms |
| 7.3 | 122 ms | 88.3 ms |

With lookup proposals, the equivalent verification budgets increase by much of the avoided draft time.

### Practical implications

- **50 tok/s code/math** is realistic at high acceptance with verification near 110–125 ms.
- **65 tok/s** demands verification around 80–100 ms depending on lookup rate and acceptance.
- **65 tok/s on generic prose** is much harder because shorter accepted prefixes dominate the equation.

If 291 ms represents the aggregate draft time of a 128-token, 27.8 tok/s run, eliminating the draft completely would improve throughput only to approximately 29.7 tok/s.

That is the strongest argument against prioritizing an entirely new drafter architecture.

## Adaptive block width

The current implementation can choose a shorter active proposal count, while `Q/dflash.py:1123–1157,2212–2222` still evaluates the full eight-position neural block before slicing its results.

`S/rad1.py:603–642` provides a natural place to improve the decision.

I would first make width selection optimize:

\[
\frac{1+\sum_{i=1}^{L-1}P(\text{first }i\text{ accepted})}
{T_{\mathrm{draft}}+T_{\mathrm{verify}}(L)+
P(\mathrm{reject})T_{\mathrm{replay}}}
\]

Use observed width-specific costs and rolling acceptance probabilities.

There is no need to introduce a learned controller. An exponentially weighted estimate over a small number of widths is sufficient.

Changing the actual diffusion input length may change proposal quality because the model was trained with a block of eight. Keep the existing block shape initially and vary verification width independently.

---

# 11. Prefill roofline

## 11.1 Useful arithmetic by subsystem

For complete 1024-token chunks, before attention score calculations:

| Component | GFLOPs/token | Share |
|---|---:|---:|
| Routed experts | 2.013 | 35.1% |
| GDN projections and convolution | 2.023 | 35.3% |
| HyperConnections | 0.685 | 11.9% |
| QSA projections | 0.571 | 10.0% |
| Shared experts and routing | 0.294 | 5.1% |
| GDN recurrent updates | 0.110 | 1.9% |
| PLE | 0.042 | 0.7% |
| **Total** | **5.739** | |

This explains a crucial architectural point.

**GDN's dense projections account for much more useful arithmetic than the GDN recurrence itself.**

A miraculous 5× faster recurrence would still leave those 30 layers' approximately two billion projection FLOPs per prompt token.

The final LM head is generally needed only for the last prompt position, unlike speculative verification.

## 11.2 2K–16K prefill roofline with 1024-token chunks

The ordinary QSA path computes a mask but still performs rectangular attention over the available prefix. The arithmetic therefore grows beyond the nominal sparse budget.

For 1024-token chunks, the approximate rectangular QK and AV arithmetic is:

\[
10\times4\times16\times256\times1024^2
\sum_{i=1}^{N/1024} i
\]

The following model includes projection FLOPs, recurrent updates, the QSA rectangle, index scoring, and one final LM head. It excludes additional arithmetic from padded expert tiles, basis transforms, nonlinearities and dequantization.

| Prompt | QSA attention | Estimated useful total | Ideal 4.6 TFLOPS roof | Utilization required for 350 tok/s | For 450 tok/s |
|---:|---:|---:|---:|---:|---:|
| 2K | 0.515 TF | 12.23 TF | 771 tok/s | 45.4% | 58.4% |
| 4K | 1.718 TF | 25.20 TF | 748 tok/s | 46.8% | 60.2% |
| 8K | 6.185 TF | 53.24 TF | 708 tok/s | 49.5% | 63.6% |
| 16K | 23.365 TF | 117.70 TF | 640 tok/s | 54.7% | 70.3% |

The measured 273.4 tok/s at 4K corresponds to approximately 1.68 useful TFLOPS, or 36.6% of the supplied FP16 ceiling.

That is already respectable for compressed MoE inference with FP32 recurrence and custom basis operations.

### The performance gap to close

At 4K:

| Goal | Required time | Reduction from 14.98 s |
|---|---:|---:|
| 300 tok/s | 13.65 s | 8.9% |
| 350 tok/s | 11.70 s | 21.9% |
| 400 tok/s | 10.24 s | 31.6% |
| 450 tok/s | 9.10 s | 39.2% |

Getting to 350 requires meaningful aggregate changes. Getting to 450 requires either a substantially improved execution architecture or approximations.

---

# 12. Why fused MoE prefill saved 1.17 GB

The old `gather_mm` implementation at `Q/model.py:3740–3776` expands every routed expert projection into a dense tensor.

For one projection:

\[
256\times512\times2048\times2
=\mathbf{536,870,912\ bytes}
\]

Gate, Up and Down each require that amount.

Across forty layers, one 1024-token prefill chunk creates:

\[
3\times536.87\ \mathrm{MB}\times40
=\mathbf{64.42\ GB}
\]

That is the aggregate expanded-weight materialization, including multiple sequential allocations. Writing those matrices and reading them for multiplication can represent up to approximately 128.85 GB of additional logical movement per chunk.

MLX does have a specialized sorted RHS gather matrix multiplication implementation, as shown in [MLX Metal matmul](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/matmul.cpp#L2776-L2785). It still consumes the expanded tensors the caller supplies.

The new implementation at `Q/prefill_mma.py:1082–1110` decodes compressed weights into threadgroup fragments and immediately performs MMA.

That removes the largest materialized tensors.

The observed 1.17 GB lower peak is consistent with avoiding approximately two overlapping 537 MB matrices plus associated temporaries. Exact attribution would require a live allocation trace.

## Why the speed gain was much smaller than the RAM gain

The fused kernel exchanges global weight expansion for:

- Repeated weight decoding.
- Index extraction and LUT reads.
- Padding of incomplete expert tiles.
- Synchronization for staged fragments.
- Less favorable matrix shapes than conventional dense Steel multiplication.

At 4K, the reported difference from 15.20 to 14.98 seconds is approximately 1.45%.

That is an excellent memory result and a modest throughput result. I would characterize it accordingly.

## 12.1 The largest remaining prefill MoE inefficiency is tile fragmentation

Current implementation:

- BM = 32.
- BN = 64.
- BK = 16.
- 128 threads.
- 12,928 bytes of TG memory for Gate/Up.
- 12,800 bytes for Down.

See `Q/prefill_mma.py:710–757,827–870,891–908`.

For a 1024-token top-8 chunk:

\[
1024\times8=8192\ \text{assignments}
\]

The mean across 256 experts is exactly 32 assignments.

This sounds ideal for a 32-row tile. In practice it creates a bad boundary effect.

| Expert assignments | Executed rows | Useful fraction |
|---:|---:|---:|
| 8 | 32 | 25% |
| 17 | 32 | 53% |
| 31 | 32 | 97% |
| 32 | 32 | 100% |
| 33 | 64 | 52% |
| 40 | 64 | 63% |
| 65 | 96 | 68% |

For routing distributed approximately around 32 assignments per expert, many experts require a nearly empty second tile.

The exact tile count is:

\[
M=\sum_{e=1}^{256}\left\lceil n_e/32\right\rceil
\]

The no-padding ideal is 256 tiles. A plausible distribution can easily produce around 375–385 tiles.

At 380 tiles:

- Useful row utilization is approximately 67.4%.
- Packed expert processing is amplified by 1.484×.
- The nominal 9.395 GB routed packed weights per chunk become approximately 13.95 GB of logical packed traversals.

This is a substantial opportunity.

### Recommended design

Keep the existing 32-row kernel for full tiles.

Generate additional worklists for:

- 16-row tails.
- 8-row tails.
- Very small residual buckets where an existing small-batch kernel is preferable.

Use GPU-generated counts and upper-bound dispatches, preserving the zero-sync design.

Do not blindly introduce three additional launches per projection. First compare a two-class 32/16 schedule against the current implementation.

The smaller configurations must preserve sufficient independent work and reuse to remain worthwhile on fourteen cores.

**Estimated benefit:** 10–25% of routed prefill time under a fragmented routing distribution, potentially 4–10% end-to-end.

## 12.2 Remove the second sort and the full inverse gather

`Q/prefill_mma.py:1083–1087`:

```python
order = mx.argsort(flat_e)
sorted_e = flat_e[order]
sorted_tok = order // eff_top_k
inv_order = mx.argsort(order)
```

The second `argsort()` is constructing the inverse of a known permutation.

That requires a scatter:

```text
inverse[order[i]] = i
```

Even better, avoid materializing the inverse-sorted Down output.

The current line 1108 builds a logical tensor of:

\[
1024\times8\times2048\times4
=\mathbf{67.11\ MB}
\]

The weighted multiplication can create another tensor of the same size before reduction.

A dedicated reduction kernel can:

- Read the sorted Down rows through a permutation map.
- Apply the routing coefficients.
- Sum the eight contributions in the same reference order.
- Write one `[1024,2048]` output.

The potential aggregate saving is multiple gigabytes of temporary traffic per 1024-token chunk across forty layers.

The existing small-batch reduction at `Q/gemv.py:2460–2551` already demonstrates the concept.

This is one of the simplest high-confidence prefill improvements.

## 12.3 Reduce BK synchronization without exceeding the SRAM cliff

The current Gate/Up K dimension requires 128 iterations of BK=16.

With two synchronization points per iteration, that approaches 256 barriers per TG.

Down requires 32 iterations, around 64 barriers.

The 8 KiB table is the dominant fixed TG allocation.

Simply doubling BK with the existing layout exceeds the stipulated 16 KB two-TG threshold.

The useful research direction is therefore:

- Load a portion of the activation fragment directly into registers.
- Investigate bypassing the full staged LUT for a compact decode variant.
- Reuse the same staging area for different phases.
- Preserve the current occupancy envelope.
- Consider exploiting the documented SIMD matrix lane layout to construct fragments directly.

This is a fundamentally different experiment from the previously losing generic dense MMA implementation.

---

# 13. Dense prefill projections

`Q/gemv.py:1396–1407` uses dense reconstruction followed by `mx.matmul()` for the large-token workload.

The dense projection inventory represents approximately **1,765,801,984 quantized weights** outside routed experts and the raw auxiliary tensors.

A complete two-byte expansion across one prefill chunk is approximately:

\[
1.766\text{B}\times2=\mathbf{3.532\ GB}
\]

Writing and consuming those reconstructed weights implies approximately 7.06 GB of additional aggregate movement per chunk.

This is much less than the old routed-expert expansion.

It also explains the failed dense MMA experiment.

For the dense projection, each reconstructed weight is reused across hundreds or thousands of tokens. MLX Steel has a highly favorable matrix multiplication problem after reconstruction.

A fused compressed kernel can lose that advantage by decoding weights repeatedly for every token tile.

### What I would actually change

Preserve Steel for the large, regular matrices.

Optimize around it:

1. Share activation basis transformations between projections consuming the same input.
2. Remove redundant conversions involving `row_alpha`.
3. Consolidate layer-local norm and projection epilogues where intermediate rounding permits.
4. Investigate paired HC projections separately from the large GDN matrices.
5. Avoid introducing temporary contiguous copies for already suitable layouts.

MLX custom kernels can require row-contiguous copies depending on their configuration. See [MLX custom Metal kernel preparation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/custom_kernel.cpp#L20-L49).

I would keep `COASTLINE_QWEN4_FUSED_PREFILL_MMA=0`.

---

# 14. GDN prefill — why WY lost and what to try instead

The existing path at `Q/model.py:2852–2880` performs:

1. Depthwise convolution.
2. SiLU.
3. Q/K/V splitting.
4. FP32 Q/K normalization.
5. Decay and beta generation.
6. Packed recurrence.
7. Output normalization and gating.
8. Output projection.

The installed MLX-LM implementation already uses a specialized packed recurrent implementation.

The repository's WY variant at `K/gdn_wy_prefill.py:111–196,234–298` uses eight-token chunks and SIMD matrix operations with FP32 state tiles.

## Why WY is disadvantaged on G13

The WY formulation introduces:

- Chunkwise Gram matrices.
- Triangular dependency solving.
- Decay products and associated stabilization.
- Additional temporary state.
- A different numerical operation ordering.
- Register pressure from retaining state tiles and chunk intermediates.

The kernel decomposes work across groups of eight output-value dimensions. With Dv=128, the query/key-side calculations can be repeated across sixteen such groups for a given value head.

That is expensive redundancy.

The ordinary recurrence already has a favorable property. Each state element is loaded, updated over a sequence of tokens and written back. Its FP32 state can remain local to the cooperating lanes.

The total useful recurrent arithmetic is only around 110 MFLOPs per token, compared with the 2.023 GFLOPs of GDN projection and convolution work.

### Better GDN engineering bets

#### A. Fuse pre-recurrence preparation for prefill

Expand the single-token specialization at `Q/model.py:2782–2793` into a multi-token implementation covering:

- Four-tap convolution.
- SiLU.
- Q/K normalization.
- Decay and beta.
- Compact convolution history.

Avoid intermediate expanded FP32 Q and K tensors.

Across thirty layers and 1024 tokens, the raw Q/K FP32 activation volume is already hundreds of megabytes before repeated elementwise passes.

#### B. Fuse post-recurrence operations

Combine output RMS normalization, sigmoid gating, output basis transform and final casting.

Preserve the state recurrence initially.

#### C. Only revisit WY with shared chunk coefficients

A more credible WY implementation would compute common chunk coefficients once per relevant head and share them across value-dimension groups.

It would need to overcome the additional storage and dispatch costs, and it would still have different floating-point behavior.

I rank this below the simpler pre/post fusion work.

---

# 15. QSA prefill — the biggest long-context opportunity

## MLX 0.32.5 is materializing attention scores for these shapes

This backend detail is particularly consequential.

In the non-NAX path, MLX 0.32.5 selects fallback attention for head dimension 256 and query length above eight, apart from a specialized causal self-attention exception involving equal query/key lengths of at least 2048.

See [MLX Metal SDPA dispatch](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/scaled_dot_product_attention.cpp#L1620-L1654) and [the fallback attention computation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/fast.cpp#L775-L865).

Your 1024-token chunks do not meet that exception.

The explicit attention score tensor alone has the shape:

\[
[1,16,1024,N]
\]

| Prefix length | One two-byte score tensor |
|---:|---:|
| 2K | 67.11 MB |
| 4K | 134.22 MB |
| 8K | 268.44 MB |
| 16K | 536.87 MB |
| 32K | 1.074 GB |

Temporary masks, softmax precision conversions, unpacked historical KV and additional output tensors are separate.

This is the clearest reason to expect peak memory problems as context grows.

## First experiment — use MLX's existing `force_fused` option

The installed MLX 0.32.5 Python interface exposes `force_fused=True`.

`Q/tq4.py:889–929` and the applicable attention calls in `Q/model.py` are the relevant locations.

The backend checks fused-kernel availability before overriding its normal heuristic. It can reject unsupported shapes.

I would test supported combinations separately:

- Raw first chunk.
- Subsequent packed-then-unpacked attention.
- QSA array-masked rectangular attention.

The objective is a memory-efficient built-in attention path. A wall-time win is uncertain because the default backend heuristic favors the fallback on these shapes.

This is a much cheaper first experiment than writing a new Metal attention kernel.

## Second experiment — exact sparse execution

The active algorithm already limits attention visibility using per-query top blocks beyond the budget.

Computing dense QK and AV matrices and masking them forfeits much of the algorithm's computational benefit.

For a fixed 2048-token attention budget, the useful selected attention at 16K would be roughly 5.5 TFLOPs across the prompt, compared with the modeled 23.36 TFLOPs of rectangular attention.

That represents approximately 17.9 TFLOPs of avoidable work, around 15% of the modeled total prefill arithmetic.

There is also substantial workspace to eliminate.

The right long-context kernel should:

1. Compute the existing per-query indexer selection.
2. Retain per-query causal partial-block semantics.
3. Stream the selected packed K/V blocks.
4. Apply online softmax.
5. Share block data among query heads.
6. Preserve the current quantization policy.

This is a substantially different design from the current tiled `mx.max` implementation.

It is probably the highest-leverage long-context project in the repository.

Changing softmax reduction order can affect floating-point parity, so I would classify a new attention reduction kernel as numerically equivalent pending validation.

---

# 16. Engram I/O audit

## 16.1 The underlying problem is random access amplification

The 4-bit table requires 72 bytes per logical row.

With sixteen requested rows per token:

\[
16\times72=\mathbf{1152\ bytes/token}
\]

The actual useful data is tiny.

### `cpu_mmap`

On a 16 KiB-page system, separate packed and scale pages can require up to roughly 32 random page accesses per token before reuse.

That can approach:

\[
32\times16\ \mathrm{KiB}
=\mathbf{512\ KiB/token}
\]

For 1024 unique-token workloads, that is around 512 MiB of potential page activity.

The actual amount depends heavily on reuse, deduplication, page residency and read-ahead.

The existing work at `Q/model.py:1068–1118,1369–1419,1546–1575,2192–2240` attacks the right problem.

However, a `MADV_DONTNEED` ring is an advisory eviction strategy. It is not a hard 256 MiB resident-memory limit.

### `ssd_stream`

With scales resident and one 4 KiB miss per requested packed row, the worst ordinary read volume is around 64 KiB per token.

The cached Engram header is 272 bytes. The packed tensor therefore starts 16 bytes off a 64-byte boundary, and a fraction of rows cross a 4 KiB boundary.

The code handles cross-page reads. The format itself could be improved in a future checkpoint revision by aligning the packed tensor.

This is a small optimization.

## 16.2 Prefetch and foreground fetch can still duplicate work

`Q/model.py:2192–2240,2390–2405,2425–2468` and `Q/dflash.py:2224–2228,2376` show substantial prefetch and overlap work.

Remaining concerns:

- Verification prefetch is initiated immediately before the target forward, leaving little independent CPU work before the gather.
- Concurrent foreground and prefetch requests can duplicate page work depending on the mode.
- Event waits should use a common deadline rather than serial independent timeout allowances.
- The `cpu_mmap` parallel and advisory paths have different sequence thresholds.

My recommendation is to measure unique missing pages, prefetched-page hit rate, foreground wait and duplicate misses before changing the I/O machinery again.

### An interesting exact optimization

For neural draft inference, the anchor is already known before the draft computation begins.

Its Engram data can be prefetched immediately, with the one important constraint that the n-gram prefix corresponds to the correct committed target history.

The repository already prefetches selected next tokens on some paths. Extend that coverage only where actual misses remain.

I would avoid speculative prefetching all sixteen candidates at every draft position. It could increase random I/O by an order of magnitude and evict the pages actually needed.

---

# 17. Peak memory and multi-turn behavior

## 17.1 Reconciling the 11.95 GB prefill measurement

| Resident component | Approximate size |
|---|---:|
| Target checkpoint | 10.538 GB |
| Q8 DFlash2 retained tensors | 0.550 GB |
| **Combined checkpoint payload** | **11.088 GB** |
| GDN FP32 state | 62.91 MB |
| GDN convolution history | 1.47 MB |
| PLE convolution history | 0.15 MB |
| TQ4 and index at 4K | 24.90 MB |
| Full draft ring | 10.44 MB |
| Some duplicated projection and normalization data | Several MB |

This puts the expected persistent working set around 11.2 GB when the drafter is resident, before temporary activations, buffer capacity slack and allocator overhead.

An 11.95 GB peak leaves approximately 750–850 MB for additional work, depending on the exact run configuration.

If the prefill benchmark was standalone without the drafter, the corresponding gap is closer to 1.4 GB.

I cannot uniquely attribute the recorded peak without the benchmark's exact resident-model configuration and allocator trace.

The following temporary allocations are credible contributors:

| Allocation | Size at 1024 tokens |
|---|---:|
| One four-stream BF16 HC activation | 16.78 MB |
| One four-stream FP32 activation | 33.55 MB |
| Routed FP32 Down output | 67.11 MB |
| Inverse-gathered routed output | 67.11 MB |
| Weighted routed output | 67.11 MB |
| Expanded 8192 × 2048 FP16 projection | 33.55 MB |
| One 4K attention score tensor | 134.22 MB |
| One 16K attention score tensor | 536.87 MB |

Several can overlap because of MLX's lazy execution and the lifetime of graph dependencies.

File-backed Engram RSS is a separate consideration.

## 17.2 HotSessionPool can consume more than expected

One full recurrent checkpoint requires approximately:

\[
62.915+1.475+0.147
=\mathbf{64.537\ MB}
\]

A full independent drafter ring adds 10.445 MB.

A long-session checkpoint can therefore retain around **75 MB**, before additional activation views or metadata.

The implementation at `Q/session.py:172–252,337–396` wisely uses offsets for target attention state. It does not require duplicating the entire target KV cache at each checkpoint.

Using the configured two hot slots and six retained checkpoints per slot as an illustrative upper scenario:

\[
2\times7\times75\ \mathrm{MB}
=\mathbf{1.05\ GB}
\]

At 16K context, two active TQ4/index allocations add approximately 199 MB.

That brings the scenario to roughly **1.25 GB in session state**, before temporary checkpoint construction, pending disk writes, view retention or mmap residency.

`S/server.py:514–518,587–598,1172–1208` can also request intermediate checkpoint boundaries that remain live until commit.

The configured retained checkpoint count is consequently not a reliable peak-memory bound.

## 17.3 Small tensor views deserve inspection

`Q/model.py:2623–2627` stores the last nine PLE convolution positions using a slice of a larger tensor.

A small view can retain the preceding 1024-token backing allocation, approximately 16.9 MB in this example.

The GDN convolution path already uses `mx.contiguous()` at `Q/model.py:2842,2854`.

MLX has logic to compact views with substantial excess backing storage. See [MLX GPU contiguous implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/gpu/primitives.cpp#L55-L66).

I would apply equivalent compact-state handling to the PLE tail and verify that persisted snapshots do not retain large backing buffers.

## 17.4 FP16 GDN state compression

Each FP16 state would save 31.46 MB.

For fourteen distinct current/checkpoint states, that could save approximately 440 MB.

The numerical risk is meaningful. The recurrent state integrates many small updates, and storing it in FP16 after every step introduces repeated rounding.

My recommendation:

| State | Storage |
|---|---|
| Active GDN recurrence | FP32 |
| Current rollback reference | FP32 |
| Hot checkpoint requiring strict reproducibility | FP32 |
| Cold checkpoint under optional memory pressure | FP16 or block-scaled compressed representation, after validation |

Compressing a stored checkpoint once and converting it back to FP32 on restore is substantially less invasive than rounding the active recurrence at every token.

It remains a near-lossless optimization.

## Suggested memory profiles

| Setting | 16 GB Mac | 32 GB M1 Pro |
|---|---|---|
| Engram | `ssd_stream` | `cpu_mmap` |
| Resident scales | Disabled or explicitly budgeted | Only if SSD mode is advantageous |
| TQ4 | Enabled | Enabled |
| Hot sessions | 1 | 2 |
| Checkpoints/session | 1–2 | 3–6 |
| Outstanding disk writes | 1 | 1–2 |
| Draft Q8 | Optional under memory pressure | Enabled |
| Large prefill chunk | 512–1024 depending on workspace | 1024 |
| Active GDN state | FP32 | FP32 |

The actual resolver at `Q/model.py:4860–4888` selects `cpu_mmap` from 20 GiB and TQ4 through 36 GiB. `S/hub.py:264–293` also influences automatic drafter loading.

On a 16 GB system, the principal danger is simultaneous transient memory, file-backed residency and retained session data. The model's nominal 11.1 GB checkpoint payload alone is not a safe memory budget.

---

# 18. Optimization tiers

## Tier A — Exact or designed to preserve the existing arithmetic

These are the projects I would prioritize.

| Optimization | Expected benefit | Confidence |
|---|---|---|
| Fix warm writer lifetime and bound outstanding snapshots | 75 MB to over 1 GB under susceptible workloads | High |
| Remove inverse permutation sort and fused routed weighted gather | 2–6% prefill, lower transient memory | High |
| Variable-size prefill expert tails | 4–10% prefill | Medium-high |
| Reuse decoded expert weights across 3–8 verification rows | 5–15% overall verification | Medium |
| Canonicalize singleton/paired MoE reduction | Correctness, potential small register cost | High |
| Fuse HC small-batch intermediates while preserving rounding | 5–12% verification, 3–8% standalone | Medium |
| True GPU top-16 candidate selection | 5–20% neural draft latency | Medium-high |
| Improve GDN preparation and epilogue fusion | 2–7% prefill | Medium |
| State-only GDN replay | Workload-dependent verification gain | Medium |
| Width-specific RAD1 decisions | 5–20% on variable-acceptance workloads | Medium |

The speedup ranges are engineering estimates. They overlap and should not be summed.

A concrete kernel rewrite belongs in this tier only if it preserves the specified arithmetic, tie handling and rollback semantics.

## Tier B — Near-lossless precision or numerical changes

| Optimization | Benefit | Main risk |
|---|---|---|
| Draft Q8 → Q4-G64 | Approximately 128.45 MB saved | Reduced proposal acceptance |
| Quantize selector codebooks from BF16 to Q8 | Approximately 119 MB saved with group metadata | Selector ranking changes |
| Quantize selector codebooks to Q4 | Approximately 183 MB saved | Candidate scoring drift |
| FP16 cold recurrent checkpoints | 31.46 MB per state | Resumed generation divergence |
| New fused sparse attention with online softmax | Large long-context memory improvement | Different softmax reduction |
| FP16 dense prefill | Already enabled and productive | Range and routing differences |
| Compressed head with different arithmetic | Lower decode/head cost | Target logit drift |

A valuable distinction is that drafter precision changes need not change the target distribution when speculative verification and rejection sampling are implemented correctly.

They can still affect deterministic reproducibility, proposal acceptance and throughput.

### Special recommendation for 16 GB systems

A Q4 drafter plus Q8 selector codebooks could save roughly **247 MB** with a relatively small implementation surface.

I would prioritize selector compression over aggressive recurrent-state quantization because the selector has no direct role in the target's recurrent state.

## Tier C — Optional algorithmic approximations

| Optimization | Outlook |
|---|---|
| Prefill top-6 experts | Already measured +8.8%. Attractive balanced preset |
| Prefill top-4 experts | Already measured +20.2%. Attractive explicitly fast preset |
| Smaller QSA budget | Potentially valuable beyond 8K, requires long-context evaluation |
| Adaptive expert count based on routing mass | More defensible than fixed top-4 across every layer |
| 8K/16K drafter shortlist | Can lower proposal cost, evaluate accepted tokens per second |
| Approximate vocabulary prediction for the target | High quality risk. Avoid for strict generation |
| Lower-precision active GDN state | Potential bandwidth saving with cumulative numerical risk |

### Adaptive top-k is the approximation I would investigate first

Instead of applying top-4 everywhere, measure the mass retained by the first four and six experts before renormalization.

Use fewer experts where the routing distribution is concentrated, while retaining eight for ambiguous routing decisions.

This could preserve a substantial part of the observed top-4/top-6 gain.

It is still approximate. It should have separate cache fingerprints and quality evaluations.

---

# 19. Prioritized engineering roadmap

I would allocate work in the following order, combining expected impact, feasibility and preservation of model behavior.

## 1. Fix numerical causality, snapshot compatibility and writer lifetime

**Files:** `Q/gemv.py`, `Q/model.py`, `Q/tq4.py`, `Q/session.py`, `S/warm_cache.py`, `S/server.py`.

- Canonicalize singleton and paired MoE accumulations.
- Keep tiled sparse prefill disabled.
- Repair TQ4 offset serialization.
- Include semantic execution settings in warm fingerprints.
- Terminate and release idle disk writers.
- Reserve disk-write memory before materialization.
- Correct the draft and prompt telemetry.

**Expected benefit:** correct benchmarking, more reliable generation, potentially hundreds of MB of retained RAM eliminated.

**Feasibility:** high.

## 2. Replace prefill MoE inverse sorting and weighted materialization

**Files:** `Q/prefill_mma.py:1082–1110`, `Q/gemv.py:2460–2551`.

Generate the inverse permutation directly and fuse the final indirect gather, routing multiply and eight-way sum.

Preserve the original reduction sequence.

**Expected benefit:** 2–6% prefill improvement and avoidance of large 67 MB transient intermediates.

**Feasibility:** high.

## 3. Build occupancy-aware B=8 expert projection variants

**Files:** `Q/gemv.py:2149–2551`, `Q/model.py:3664–3684`.

Collect expert multiplicity statistics and introduce specialized four-row and multi-row weight-reuse kernels.

Keep the current singleton path competitive and avoid increasing its register footprint.

**Expected benefit:** 5–15% overall verification improvement, potentially more on related speculative tokens.

**Feasibility:** medium.

## 4. Add B=2–8 HyperConnection fusion

**Files:** `Q/model.py:901–1008,4174–4183`, `Q/megakernel.py`, `Q/basis.py`.

Extend the successful standalone strategy to the verification path. Focus on skinny projection epilogues, four-stream operations and redundant basis transformations.

**Expected benefit:** 5–12% verification improvement and a possible additional standalone gain.

**Feasibility:** medium.

## 5. Introduce variable-sized prefill expert tails

**Files:** `Q/prefill_mma.py:561–653,710–870,891–1045`.

Start with 32-row full tiles and 16-row residual tiles.

Keep the K-dimension arithmetic identical. Measure useful rows divided by executed rows and packed bytes decoded per prompt token.

**Expected benefit:** 4–10% prefill throughput.

**Feasibility:** medium-high.

## 6. Replace rectangular QSA prefill at long context

**Files:** `Q/model.py:3104–3133,3241–3269,3345–3458`, `Q/tq4.py:889–929`.

First test supported built-in fused SDPA combinations. Then implement per-query sparse selection with streaming packed KV attention.

**Expected benefit:** potentially hundreds of MB of peak memory at 16K, with substantial throughput improvements as context grows.

**Feasibility:** medium for the built-in experiment, lower for the custom kernel.

## 7. Optimize DFlash selection and verification-width decisions

**Files:** `Q/dflash.py:885–950,1110–1164,2200–2285`, `K/parallel_argmax.py`, `S/rad1.py:603–642`.

Implement deterministic GPU top-16 selection. Learn width-specific verification and replay costs from existing cycle counters.

Keep full-vocabulary target verification.

**Expected benefit:** lower neural proposal latency and potentially 5–20% higher end-to-end throughput on variable-acceptance workloads through better width selection.

**Feasibility:** medium-high.

## 8. Improve GDN and standalone 3-bit projection kernels

**Files:** `Q/model.py:2757–2896`, `Q/fused.py`, `Q/megakernel.py`, `Q/gemv.py`.

- Fuse GDN pre/post preparation.
- Optimize the Down projection's decode instruction count.
- Explore reduced LUT staging through register-oriented fragment processing.
- Retain the existing recurrence and Steel dense prefill baseline.

**Expected benefit:** meaningful combined progress toward 30 tok/s standalone and 350 tok/s prefill.

**Feasibility:** medium to low, depending on the compiled Metal register footprint.

---

# 20. What I would explicitly stop pursuing for now

| Approach | Reason |
|---|---|
| Persistent multi-TG grid barriers | The G13 forward-progress failure is architectural |
| Eliminating split-mode dummy barriers | Already addressed by `split_v2` |
| Generic dense fused prefill MMA | Measured regression and poor weight reuse economics |
| Global command-buffer limit increases | Measured Qwen4 regression |
| Repeating deferred GDN unchanged | Already negative on the target hardware |
| Existing WY prefill kernel | Additional coefficient work and register pressure |
| Replacing the shortlist with another basic fused GEMM | Existing implementation already performs this |
| Aggressive TQ4 compression below four bits | Small memory benefit at ordinary context lengths, meaningful quality risk |
| A large persistent expert cache of expanded FP16 weights | Incompatible with the desired memory envelope |
| Large hierarchical draft vocabulary machinery | The likely 18–22 ms neural draft cost limits its payoff |

---

# 21. Realistic performance outlook

These are my engineering targets for the specified M1 Pro, assuming a warm model, comparable workloads and the current memory configuration.

| Metric | Existing evidence | Reasonable next milestone | Aggressive target |
|---|---:|---:|---:|
| Standalone decode | 15.8–25.0 tok/s | 26–30 | 32–35 |
| Neural drafting | Historical ~20 ms | 15–18 ms | 10–13 ms |
| B=8 verification | Historical ~140 ms | 105–120 ms | 80–95 ms |
| Speculative code/math | 27.8–39.4 tok/s, historical 50.12 | 45–55 | 60–65+ |
| 4K prefill | 273.4 tok/s | 310–350 | 375–400 |
| Approximate prefill | 328.4 tok/s at 2K | 370–400 | 425–450 |
| Resident target and drafter | ~11.10 GB | ~11.10 GB exact | ~10.85 GB with draft compression |
| Long-context prefill workspace | Context dependent | Avoid rectangular score materialization | Bounded sparse attention workspace |

The historical `../opt-qwen4/PLAN.md:255–264` also records approximately 25.34 tok/s short-context standalone and 22.65 tok/s at 4K. Those figures support the feasibility of approaching 30 tok/s, although they are not fresh measurements of HEAD.

From 25 tok/s, achieving 30 requires removing 6.67 ms per token. That is a demanding but credible combination of MoE, HC, GDN and dispatch improvements.

From 15.8 tok/s, achieving 30 requires removing nearly 30 ms. Before undertaking any major kernel redesign, reconcile why those two baselines differ so substantially under comparable Engram, context, memory-pressure and generation conditions.

---

## Final verdict

The repository already has a sophisticated inference architecture for G13. The most productive improvements now lie in the interaction between compressed computation, batching and memory lifetime.

My strongest conclusions are:

1. **The 291 ms draft figure is almost certainly cumulative.** Historical evidence points to approximately 20 ms per neural call.
2. **The 49K shortlist is already implemented using an appropriate compressed Metal kernel.**
3. **Target verification is the main speculative bottleneck.** Concentrate on routed weight reuse and small-batch HyperConnections.
4. **Prefill MoE has considerable remaining scheduling waste.** Variable tails and eliminating inverse materialization are the most attractive near-term projects.
5. **Long-context QSA is leaving substantial performance and memory on the table** because of MLX's D256 fallback behavior.
6. **There are genuine correctness issues to resolve before advertising universal losslessness.** Sparse selection causality, speculative reduction consistency and disk-cache compatibility are the most important.
7. **30 tok/s standalone, 50+ tok/s speculative and 350 tok/s prefill are credible engineering goals.** Sustained 65+ speculative and 450 exact prefill require significantly stronger evidence.

If I were allocating the next engineering sprint, I would spend it on verification arithmetic consistency, the B=8 MoE/HC paths, and the prefill MoE reduction and tail scheduler. Those projects have the strongest combination of architectural evidence, measurable headroom and feasibility on this particular GPU.