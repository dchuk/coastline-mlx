# Inkling-2-Mini — M1 Pro GPU architecture audit

**Reviewed commit `64f6558`.** I inspected the requested source files, the session-management implementation, relevant tests, the local checkpoint’s safetensors metadata and expert-rate distributions, and the applicable MLX 0.32.5 Metal backend source.

I made no file changes, loaded no model into MLX, and ran no GPU benchmarks.

## Executive verdict

The largest remaining opportunities are **eliminating repeated expert-weight expansion, redesigning speculative attention around multiple queries, and reducing the lifetime of large intermediate tensors**.

The existing optimizations are substantial. The jump from 70.8 to 150.1 prefill tok/s is particularly significant. However, the implementation still has architectural inefficiencies that explain why further conventional kernel fusion has encountered diminishing returns.

| Objective | Current | Engineering target | Assessment |
|---|---:|---:|---|
| Short plain decode | 39–40 tok/s reported | 45–52 | Plausible if the baseline is confirmed |
| Long decode | 18.4 tok/s | 24–30 | Worth pursuing |
| Long decode | 18.4 tok/s | 36.8+ | Stretch goal, workload-dependent |
| Exact 4K prefill | 150.1 tok/s | 180–205 | Credible optimization target |
| Exact 4K prefill | 150.1 tok/s | 250 | Requires a substantially better grouped GEMM implementation |
| Exact 4K prefill | 150.1 tok/s | 300+ | Physically possible, currently unsupported by performance evidence |
| 4K prefill peak | 9.51–10.08 GB | 7.1–7.5 GB | Strong architectural opportunity |
| 4K prefill peak | 9.51–10.08 GB | 6.5 GB | Aggressive, especially with DSpark resident |

These are engineering targets, not measured predictions.

**I also found several correctness and memory-management defects serious enough to address before further optimization**, including an apparent checkpoint-rewind corruption bug, a causality violation in sparse prefill, and a persistent background-writer memory retention problem.

---

# 1. Critical correctness review

All abbreviated Inkling source paths below are relative to `src/coastline_mlx/inkling2/`. Other paths are relative to `src/coastline_mlx/` unless otherwise indicated.

## 1.1 Critical — Local-ring checkpoints can silently lose historical KV

**Locations**

- `qwen4/session.py:180–195`
- `qwen4/session.py:263–281`
- `inkling2/model.py:445–465`
- `inkling2/model.py:615–623`
- `warm_cache.py:267–277`

This is the most important finding in the audit.

The snapshot implementation stores references directly.

```python
kv_meta.append((int(kv.offset), int(kv.ring_ptr), kv.k, kv.v))
```

Subsequent local-cache appends perform indexed assignment.

```python
self.k[p:end] = k16
self.v[p:end] = v16
```

The snapshot and live cache reference the same Python MLX array object.

I checked the actual [MLX 0.32.5 indexing implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/python/src/indexing.cpp#L917-L941). Indexed assignment overwrites the source array's descriptor with the result of a slice update.

That distinction matters. Even if MLX preserves the original backing allocation for existing computation graphs, the snapshot still references the Python object whose descriptor has changed.

### Concrete failure sequence

1. Fill a local ring with 1,024 tokens.
2. Capture a checkpoint at offset 1,024, pointer zero.
3. Append two continuation tokens, overwriting physical slots zero and one.
4. Rewind to the checkpoint.
5. Append one different continuation token.

Physical slot one can still contain the abandoned continuation. The attention kernel considers that slot valid historical context.

The same problem affects delayed serialization of interior checkpoints to disk.

A full-window append happens to rebind the array at `model.py:448–449`, potentially hiding the defect during ordinary 1,024-token prefill chunks.

The existing test at `tests/test_inkling2_tq4_kv.py:623–656` captures at token 16 and appends to token 24. It never exercises overwritten valid history.

### Recommended fix

Use independent array descriptors for the saved and restored local rings, or change local updates to functional operations that rebind the live cache arrays.

The snapshot needs to remain immutable across **multiple** rewinds.

Add a regression test covering:

- Full ring.
- Two or more overwritten slots.
- Rewind and divergent suffix.
- Second rewind.
- SSD serialization after overwrites.
- Comparison of chronological KV and subsequent logits against cold execution.

**Invalidate previously persisted Inkling checkpoints when deploying the fix.**

This is a high-confidence source-level finding. I did not execute the reproducer.

---

## 1.2 Critical for the optional feature — Sparse global prefill violates causality

**Location:** `fused.py:3592–3663`

The selection mechanism pools all queries in a 64-query tile.

```python
q_tile_mean = mx.mean(
    q_f32.reshape(n_qt, bq, 8, 3, 128), axis=1
)
```

Those pooled queries determine which historical KV blocks every query in the tile attends to.

The Metal kernel subsequently masks future keys correctly. That does not prevent future **queries** from influencing the selected historical keys.

For example, query 2,496 can depend on the content of query 2,559 through the selected-block list.

This is a genuine causal dependency.

The existing tests miss this exact case.

- `tests/test_inkling2_prefill_accel.py:750–755` perturbs future K/V at position 2,500.
- Lines `757–767` perturb future queries at position 2,560, which is aligned to a complete query-tile boundary.

The missing test perturbs queries starting at 2,500 and checks outputs through 2,499.

### Additional problems

- `fused.py:3615–3625` truncates the supposedly preserved relative-position band when the budget is too small.
- A complete 64-query tile requires up to 1,151 keys for the union of its 1,024-token local bands and 64 sink tokens, before alignment overhead.
- The budget resolver permits smaller values.
- `model.py:1492–1499` materializes chronological KV for the sparse path.
- `kv_tq4.py:2050–2058` consequently expands the entire compressed global cache into FP16.
- That expansion also omits the optional QJL residual.

The sparse implementation therefore undermines the memory advantages of TQ4 precisely where sparse attention becomes interesting.

**Recommendation:** Keep it disabled. Redesign selection around a causal query representation, absolute tile boundaries, and direct packed-KV consumption before revisiting performance.

---

## 1.3 High — Exact plain and speculative execution can use different target arithmetic

**Locations**

- `model.py:1558–1568`
- `model.py:1610–1629`
- `model.py:1935–1958`
- `speculator.py:835–855`
- `speculator.py:1027–1045`

Tail narrowing activates when prefill requests only the final hidden state and does not capture taps.

```python
tail_narrow = (
    last_only
    and (not capture_taps)
    and (t_cur >= 32)
    ...
)
```

This changes the last visit's MLP to a four-token operation.

The four-token dependency argument is mathematically correct. The final convolution genuinely needs only four inputs.

The numerical implementation differs.

| Operation | Plain narrowed prefill | DSpark tap-capturing prefill |
|---|---|---|
| Final MLP rows | 4 | Full chunk |
| MoE implementation | Small-B AoSoA | SGMM or FP16 gather |
| Weight scaling and rounding | Decode-style | Prefill-style |
| Approximate routing override | Forced top-8 | Configured prefill top-K |

The repository already acknowledges this in `tests/test_inkling2_mlxfast_opt.py:416–456`. Production arithmetic is compared using cosine similarity and relative error. The stricter comparison substitutes uniform FP32 MoE execution.

Therefore, a greedy match over a short continuation does not establish bit-identical target behavior between plain and speculative modes.

There is another numerical difference between the BF16 dynamic short-convolution projections in `model.py:1466–1469` and the fused decode implementation in `fused.py:3770–3786`.

### Recommendation

Establish an explicit exact-reference arithmetic mode.

For the final MLP, either:

- Use the same four-row arithmetic for the tail in both modes while retaining the earlier tap rows needed by DSpark.
- Disable narrowing for strict cross-mode validation.

The current tail optimization is reasonable as a numerical optimization. Its exactness needs a narrower definition.

---

## 1.4 High — SSD cache fingerprints omit execution semantics

**Locations**

- `warm_cache.py:38–68`
- `warm_cache.py:655–686`
- `server.py:578–584`

The fingerprint includes model identity, selected dimensions and KV format. It omits several settings that change the actual target state.

Examples include:

- `COASTLINE_PREFILL_MOE_TOPK`
- Sparse global prefill budget.
- Fused prefill MMA arithmetic.
- Tail narrowing behavior.
- Weight revision or a stable checkpoint-content identifier.
- Cache implementation version.

A user could run approximate top-4 prefill, persist an interior checkpoint, restart in exact top-8 mode, and restore the approximate state under the same fingerprint.

That contaminates the exact mode and can invalidate benchmark comparisons.

### Recommendation

Include a versioned numerical configuration in the fingerprint, together with a checkpoint revision or manifest digest.

Keep performance-only flags out of the fingerprint when their arithmetic is demonstrably identical.

---

## 1.5 High — WarmDiskCache retains the last serialized tensors indefinitely

**Locations**

- `warm_cache.py:538–561`
- `warm_cache.py:607–653`
- `warm_cache.py:774–779`
- `server.py:964–986`

The writer is a daemon thread whose target is a bound method.

After completing a write, the loop returns to:

```python
item = self._write_q.get()
```

While blocked waiting for the next item, the previous `item` and `tensors` local variables remain referenced.

Consequently, the last serialized cache can remain resident indefinitely.

There is a second lifetime problem. The writer supports a `None` sentinel, but the engine shutdown path only flushes its queue. The thread remains alive, retaining `self`.

Approximate retained tensor payload at a full 16K context:

| Format | Last serialized cache |
|---|---:|
| Global TQ4 + local FP16 | 314 MB |
| All FP16 | 708 MB |

Backing views can retain additional allocation capacity.

Repeated model unload/reload cycles can compound this retention.

### Recommendation

- Release `item` and `tensors` in the writer's `finally` block.
- Add an idempotent writer shutdown operation that sends the existing sentinel and joins the thread.
- Invoke it from engine shutdown.
- Bound queued persistence by bytes, since 16 queued snapshots can be substantially larger than the nominal RAM budget.

This is straightforward maintenance with significant potential memory savings.

---

## 1.6 High — The two-checkpoint RAM limit is applied too late

**Locations**

- `server.py:1172–1197`
- `speculator.py:841–855`
- `speculator.py:1047–1073`
- `qwen4/session.py:542–565`
- `qwen4/session.py:829–865`

`max_checkpoints=2` limits retained checkpoints **after session commit**.

The active generation can accumulate a much larger `extra_checkpoints` collection.

Each independently preserved full local-ring snapshot has approximately:

```text
Local ring KV       167.772 MB
Convolution states    3.834 MB
Total               171.606 MB
```

Twelve independent periodic snapshots can represent **2.06 GB** before accounting for the current cache and other special checkpoints.

The actual number depends on backing-storage sharing and where the prompt is segmented. Correcting the aliasing bug makes this issue more important.

There is already an unused `persist_prefix_fn` parameter at `speculator.py:784` and `935`.

Use it to persist useful interior checkpoints when they are captured, retain only the root and latest ones in memory, and apply bounded writer backpressure.

---

## 1.7 High — Closing a speculative plain burst can drop draft history

**Locations**

- `speculator.py:1141–1203`
- `speculator.py:1509–1528`
- `server.py:1711–1713`
- `server.py:1967–1988`

The double-buffered plain-burst generator accumulates tap chunks in a local list.

It yields tokens before merging and appending that list.

If the outer server stops iteration at EOS or a stop sequence, generator closure can bypass the normal tap flush.

The outer cleanup handles the pending lookahead and previously registered taps. It does not own all the completed tap chunks in the inner generator.

The target cache may have consumed tokens whose corresponding DSpark state is missing.

The subsequent prefix-advance logic can recover the position by skipping history, degrading draft quality and acceptance.

**Fix:** Register completed taps before each yield, or guarantee their exactly-once delivery through an inner `finally` block.

Also test early closure at every position within a double-buffered burst.

---

## 1.8 Medium — Unbounded DSpark restoration can attend artificial zero tokens

**Location:** `speculator.py:197–234, 289–307`

The unbounded cache uses the absolute offset as its valid buffer length.

`advance_skipped()` clears arrays and advances the absolute offset.

The next append allocates a zero-filled buffer large enough to include the skipped prefix, then returns the full prefix including those zeros.

This creates artificial attention keys and values.

The default bounded-window implementation avoids this particular failure because it tracks `buf_len` separately.

For the unbounded option, maintain separate absolute RoPE position and valid-history length.

---

## 1.9 Medium — Sampling equivalence and reproducibility have edge cases

**Locations**

- `rad1.py:859–865`
- `rad1.py:880–910`
- `rad1.py:953–965`
- `speculator.py:718–735`
- `speculator.py:1205`
- `speculator.py:1378–1439`

The dense sampling path includes every token tied at the top-K threshold.

The sparse path chooses exactly K indices through `argpartition`.

Top-p cutoff arithmetic also differs between the host and device paths.

Additionally:

```python
verify_rng = random.Random()
```

creates a separate, unseeded random generator.

These differences can affect reproducibility and exact sampling equivalence, especially with tied logits or nucleus thresholds near a cumulative-probability boundary.

The speculative rejection-sampling structure is fundamentally sound. Define one filtering and tie-breaking contract, and ensure all paths implement it.

---

## 1.10 Additional findings

| Severity | Location | Finding |
|---|---|---|
| Medium | `prefill_mma.py:555–557, 719–737, 780–785` | The public MMA wrapper accepts explicit `m` that can disagree with `row_alpha.shape[1]`. The shader derives its output stride from the latter while Python allocates using the former. Invalid arguments can produce out-of-bounds writes. |
| Medium | `warm_cache.py:362–416` | FP16 restoration does not comprehensively validate per-visit shapes, dtypes, pointer bounds, convolution shapes and consistent offsets. |
| Medium | `model.py:1913–1925` | Shared local/global decode metadata assumes all visits have consistent offsets and local pointers. Validate this on restoration. |
| Medium | `cli.py:14–30` | The command-buffer boost detection examines every CLI argument for `"inkling"`, including prompt text. |
| Medium | `__init__.py:5`, `hub.py:9`, `inkling2/__init__.py:5`, `aosoa.py:22` | The package import chain can import MLX before the CLI's supposedly pre-import environment setup. |
| Medium | `speculator.py:89–103, 982, 1118–1122` | Speculative prompt throughput includes cached tokens, and aggregate generation statistics include the first token despite starting generation timing after prefill. |
| Medium | `model.py:1450–1455`, `aosoa.py:557–563` | Cached dense weights bypass the fused dense MMA toggle. Benchmark comparisons need explicit loop-cache settings. |
| Low | `model.py:108–120` | The `"bf16"` KV option resolves to FP16. On a 32 GiB Mac, automatic selection also resolves to FP16 unless overridden. |
| Low | `gemv.py:1540` | Invalid token IDs silently clamp to the final padded embedding row, including negative IDs after unsigned conversion. |
| Low | `speculator.py:796–800, 970–978` | A positive prefix length with an absent or incorrectly positioned cache can silently skip prompt tokens. |
| Low | `model.py:1004–1031, 1610–1617` | The legacy `persistent_80tg` argument is propagated but unused by the active MoE implementation. |
| Low | `kv_tq4.py:12–14, 121–139` | The optional QJL residual documentation overstates unbiasedness for this fixed structured Hadamard/sign construction. |

Regarding command buffers, MLX's actual commit decision is made through its Metal encoder configuration. The import ordering issue does not prove the measured boost is ineffective. It does mean the CLI cannot guarantee its advertised pre-import behavior. [MLX Metal device source](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/device.cpp#L530-L534)

### Areas that looked sound

I found no convincing evidence of a threadgroup barrier race in the default AoSoA decode or normal TQ4 decode kernels.

The checkpoint's active rate vectors, codebook identifiers and permutations examined were consistent with the supported representation.

The basis-transform implementation in `basis.py:120–158, 203–229, 606–677` is structurally coherent. I would preserve its operation order for exact-mode work.

The G13-specific decision to use AoSoA over the older generic GEMV implementations is sensible.

---

# 2. Hardware roofline

## 2.1 Model anatomy from the actual checkpoint

Rather than treating the advertised 1.69 bpw as a uniform representation, I inspected the checkpoint metadata and per-expert rates.

The model has 24 physical layers and 48 executed visits.

| Component | Quantity |
|---|---:|
| Hidden size | 2,304 |
| Query heads | 24 |
| KV heads | 8 |
| Head dimension | 128 |
| Expert intermediate dimension | 1,152 |
| Experts per layer | 128 |
| Active experts per token | 8 |
| Core layers | 6–17 |
| Core passes | 3 |
| Local attention visits | 40 |
| Global attention visits | 8 |
| Message-gated visits | 24 |
| Padded vocabulary | 200,064 |

Source: `model.py:319–353, 401–411, 870–977, 1970–1993`.

### Actual checkpoint storage

Decimal GB and MB throughout this audit.

| Component | Bytes | GB |
|---|---:|---:|
| Packed MoE weights | 4,767,952,896 | 4.768 |
| Packed dense attention projections | 233,570,304 | 0.234 |
| Packed language-model head | 172,855,296 | 0.173 |
| Packed embedding | 129,641,472 | 0.130 |
| Remaining tensors and representation overhead | 189,614,408 | 0.190 |
| **Decoder total** | **5,493,634,376** | **5.494** |
| DSpark checkpoint | 178,737,784 | 0.179 |

A crucial observation is that the core MoE layers have higher average packed weight costs than the outer layers.

Weighting the physical MoE storage by visit frequency gives:

```text
All-expert packed MoE traffic across 48 visits
= 10,118,504,448 bytes
```

Uniform routing therefore implies:

```text
Expected active expert traffic per token
= 10,118,504,448 × 8 / 128
= 632,406,528 bytes
```

Using the actual rate distributions, selecting the eight smallest or largest combined gate/up/down experts per visit yields theoretical extremes of approximately **503–831 MB**.

Routing patterns matter.

---

## 2.2 B=1 decode weight traffic

The dense attention projections contain:

```text
Q       2304 × 3072
G       2304 × 3072
K       2304 × 1024
V       2304 × 1024
O       3072 × 2304
────────────────────
Total   25,952,256 weights per visit
```

At 3 bpw over 48 visits, that is 467.14 MB.

| Component | Expected MB/token |
|---|---:|
| Selected MoE experts | 632.41 |
| Dense Q/G/K/V/O | 467.14 |
| Relative-position and sink projections | 90.24 |
| Router | 28.31 |
| Message gates | 113.25 |
| Dynamic convolution projections | 2.36 |
| LM head | 172.86 |
| **Total principal weights** | **1,506.56** |

This is a useful-weight traffic model. It excludes repeated LUT staging, scale metadata, activation traffic, temporary arrays, cache-update copies, and implementation-dependent cache misses.

The ideal bandwidth time for these principal weights is already:

\[
1.50656/200 = 7.53\text{ ms/token}
\]

That yields approximately **132.8 tok/s** before KV traffic and other work.

The model being 5.49 GB resident does not imply 5.49 GB of weight reads per generated token.

---

## 2.3 Decode FLOPs

Using two FLOPs per multiply-accumulate:

| Component | GFLOPs/token |
|---|---:|
| Eight selected experts × 48 visits | 6.115 |
| Dense attention projections | 2.491 |
| Router, message gates, relative projection and dynamic projections | 0.234 |
| Language-model head | 0.922 |
| **Linear operations** | **9.763** |

The attention matmul contribution at context length \(L\), with \(W=\min(L,1024)\), is:

\[
F_\text{attention}=12288(40W+8L)
\]

The relative-position dot products add approximately:

\[
F_\text{relative}=768\cdot48W
\]

These are useful mathematical FLOPs. The packed-weight decoding, nonlinearities, basis transforms, FP32 reductions, exponentials and synchronization consume additional machine cycles.

Your supplied hardware gives a roofline crossover at:

\[
\frac{4.6\text{ TFLOPS}}{200\text{ GB/s}}=23\text{ FLOPs/byte}
\]

Short-context B=1 decode operates around 6–7 useful FLOPs/byte.

It is fundamentally bandwidth-oriented, with meaningful additional instruction and dispatch limitations.

---

## 2.4 KV traffic and long-context decode

The 40 local FP16 rings require:

\[
40\times1024\times8\times128\times2\times2
=167,772,160\text{ bytes}
\]

Each global TQ4 KV head stores:

```text
K codes       64 B
K scales       4 B
V codes       64 B
V scales       4 B
──────────────────
Total        136 B
```

Across all eight global visits and eight KV heads:

```text
TQ4      8,704 bytes/context token
FP16    32,768 bytes/context token
```

Verified against `kv_tq4.py:1933–1945, 1996–2036`.

The useful KV read volume per generated token is approximately:

\[
D_\text{KV}=163840W+
\begin{cases}
8704L & \text{TQ4}\\
32768L & \text{FP16}
\end{cases}
\]

The shared-KV implementation already reuses the same KV load across three query heads within a SIMD group. Multiplying the decode KV footprint by three would overstate the ideal primary reads.

### Decode roofline table

These are optimistic ceilings assuming each principal weight and KV element is streamed once, using the expected routing distribution.

| Context | Useful GFLOPs | Total TQ4 GB | Total FP16 GB | TQ4 ceiling tok/s | FP16 ceiling tok/s |
|---:|---:|---:|---:|---:|---:|
| 128 | 9.84 | 1.529 | 1.532 | 130.8 | 130.6 |
| 1,024 | 10.40 | 1.683 | 1.708 | 118.8 | 117.1 |
| 4,096 | 10.71 | 1.710 | 1.809 | 117.0 | 110.6 |
| 8,192 | 11.11 | 1.746 | 1.943 | 114.6 | 102.9 |
| 16,384 | 11.91 | 1.817 | 2.211 | 110.1 | 90.5 |
| 32,768 | 13.52 | 1.960 | 2.748 | 102.1 | 72.8 |
| 65,536 | 16.75 | 2.245 | 3.822 | 89.1 | 52.3 |
| 131,072 | 23.19 | 2.815 | 5.969 | 71.0 | 33.5 |

### Why the reported 18.4 tok/s requires investigation

You did not specify the exact context length and speculative mode associated with 18.4 tok/s. That prevents an exact attribution of the slowdown.

Taking 16K as an illustrative case:

| Metric | Short B=1 | 16K FP16 | 16K TQ4 |
|---|---:|---:|---:|
| Reported throughput | 40 | 13.6 | 18.4 |
| Wall time/token | 25.00 ms | 73.53 ms | 54.35 ms |
| Ideal principal traffic time | 7.64 ms | 11.06 ms | 9.08 ms |
| Useful bandwidth equivalent | 61.2 GB/s | 30.1 GB/s | 33.4 GB/s |

At 16K, the additional principal TQ4 traffic relative to 128 tokens costs only **1.44 ms at peak bandwidth**.

Your reported wall-time difference is approximately **29.35 ms**.

Likewise, switching FP16 global KV to TQ4 saves 394 MB of principal reads at 16K. At peak bandwidth that represents 1.97 ms, while the reported improvement is 19.18 ms.

Even allowing for substantially lower effective bandwidth, the simple KV storage calculation is insufficient to explain that gap.

Possible contributors include:

- Different actual context lengths.
- Different speculative scheduling and acceptance.
- Additional cache copies from slice updates.
- Lower effective bandwidth in the long-context attention kernels.
- Split-K reductions and repeated query preparation.
- Different benchmark methodology.

### An important benchmark discrepancy

`cli.py:844–880` creates a synthetic prefill prompt, benchmarks it, deletes the cache, and then runs decode against separate short domain prompts.

Consequently, specifying `--pp-len 16384` does not itself demonstrate 16K decode performance.

The repository's `docs/KINETIC_OPTIMIZATION_ANALYSIS.md:94–104` also contains earlier M1 Pro measurements implying plain decode around 17–19 tok/s. The README's 39.1 tok/s prose result is explicitly an M4 Max result.

Your newer 39–40 tok/s measurement may well be valid. I would establish that all compared results use the same GPU, target arithmetic, prompt, retained cache, and generation mode before treating the difference as a pure context-length regression.

**The analytical roofline establishes substantial headroom. It cannot identify an exact realized hardware ceiling without timing and memory counters.**

---

# 3. Decode kernel audit

## 3.1 The implementation still dispatches approximately 860 custom kernels per generated token

From the actual G13 B=1 execution graph:

| Operation | Non-message visit | Message-gated visit |
|---|---:|---:|
| AttnRes, message gate, normalization and basis | 1 | 4 |
| Q/G/K/V and relative/sink | 1 | 1 |
| Post-projection, K/V convolution and normalization | 1 | 1 |
| Split-K GQA partial and combine | 2 | 2 |
| Output basis | 1 | 1 |
| Output projection | 1 | 1 |
| Output convolution and MLP preparation | 1 | 5 |
| Router and top-8 | 2 | 2 |
| Gate/up, intermediate, down, final MoE | 4 | 4 |
| **Total** | **14** | **21** |

The full long-context step is approximately:

```text
24 × 14 non-message visits      336
24 × 21 message visits          504
8 × 2 TQ4 pack operations        16
Embedding, pass messages,
final norm and greedy head        7
───────────────────────────────────
                                 863
```

This excludes MLX-native slicing, cache assignment, concatenation, materialization and miscellaneous operations.

Relevant source:

- `model.py:1254–1297, 1368–1444, 1570–1629`
- `fused.py:2580–2608, 2768–2802, 3028–3077`
- `aosoa.py:901–940, 1159–1207`
- `kv_tq4.py:1117–1144`

Even an average uncovered dispatch/dependency cost of 3–5 microseconds would represent 2.6–4.3 ms per token.

The actual amount must be measured, since encoding and GPU execution can overlap.

The current command-buffer boost helps amortize submission overhead. It cannot eliminate serial dependencies between thousands of small operations.

### Important correction concerning `rel_logits`

Decode does **not** materialize the full relative-logit tensor.

`fused.py:2442–2463` and `kv_tq4.py:418–444` incorporate the 16-dimensional relative projection into online attention.

The four short convolutions are also extensively fused during decode.

I would avoid another broad fusion effort aimed at those already-fused operations.

---

## 3.2 Full local rings serialize speculative attention by query

**This is the strongest decode-side architectural finding.**

`model.py:1393–1407` explicitly performs:

```python
for j in range(t):
    kv_cache.append(...)
    attn_rows.append(gqa_online_decode_rel(...))
```

Once the ring is full, B=6 verification runs six sequential attention operations per local visit.

Across 40 visits:

| Width | Local attention calls | Split-K dispatches |
|---:|---:|---:|
| 1 | 40 | 80 |
| 2 | 80 | 160 |
| 4 | 160 | 320 |
| 6 | 240 | 480 |
| 7 | 280 | 560 |

At B=6, this adds approximately 400 custom attention dispatches beyond B=1.

The G13 compact dense path also separates relative/sink projection at B≥2, adding another 48 dispatches.

The resulting B=6 verification graph can exceed **1,300 custom dispatches**, before native MLX cache operations.

### Tier A redesign — Virtual append with multi-query ring attention

Keep the original ring intact during verification.

Supply the attention kernel with:

```text
Original K/V ring
Original absolute offset
Original physical ring pointer
New K/V rows, B ≤ 7
Query row index
```

For query `j`:

```text
query_abs = old_offset + j
first_abs = max(0, query_abs - 1023)
```

For each chronological key:

```text
if key_abs < old_offset:
    read original ring at mapped physical slot
else:
    read new_kv[key_abs - old_offset]
```

The kernel can process all B query rows in one dispatch grid.

After verification, append only the accepted prefix to the real ring.

Benefits:

- Eliminate serialized per-query ring updates.
- Eliminate most provisional ring writes.
- Eliminate rejected-slot restoration loops.
- Eliminate the need for speculative local-ring backups.
- Preserve the existing chronological reduction order.
- Enable reuse of historical KV across verification queries.

`model.py:566–635` becomes appreciably simpler.

This is the first custom attention kernel I would implement.

---

## 3.3 The TQ4 global kernel repeats query transformations excessively

**Location:** `kv_tq4.py:343–418`

The current kernel uses:

```text
BS = 256 keys
SG = 8
Three query heads per KV head
```

Every SIMD group independently prepares the same query heads, including:

- Relative query scaling.
- L2 normalization.
- Positional logarithmic scaling.
- Rademacher sign multiplication.
- Two H64 transforms per query head.

At 16K:

```text
64 Split-K blocks × 8 SIMD groups
= 512 repetitions of query preparation per query head
```

The global relative-position bias applies only to the newest 1,024 keys. The older 15,360 keys have no relative contribution.

### Tier A redesign

Prepare transformed queries once per query/head, ideally within the existing post-projection operation.

Pass the following directly to the attention kernel:

```text
Rotated query FP32
Prepared relative query
Absolute position
Sink
Gate
```

Specialize the historical portion of the scan to omit relative-position work.

Keep the original key processing and accumulation order.

The default TQ4 split-K kernel's threadgroup footprint is already approximately 12.5 KB. Adding another large shared array for query reuse inside every threadgroup would risk approaching your occupancy boundary. A small precomputed device tensor is attractive here.

### The combine kernel deserves separate attention

`kv_tq4.py:1017–1044` performs two sequential loops over partial blocks with only 24 threadgroups per query.

At 16K that is 64 iterations per loop. At 128K it becomes 512.

A hierarchical reduction can improve utilization at extreme context lengths, although changing reduction order moves the operation into numerical-equivalence territory.

I would first try a more parallel implementation preserving the existing order within each output component.

---

## 3.4 TQ4 cache expansion causes periodic large copies

`kv_tq4.py:1898, 2003–2036` grows global arrays in 256-token increments using concatenation.

At 16K, an expansion involves approximately 142.6 MB of existing global TQ4 storage across all visits.

At 64K, approximately 570.4 MB.

These are periodic latency spikes and can temporarily increase active memory.

**Simple exact fix:** Reserve capacity for the known incoming prefill length plus a bounded generation allowance before starting execution.

A full custom paging system is unnecessary for this particular failure mode.

---

## 3.5 Register pressure and threadgroup SRAM

The fused output-to-MLP kernel in `fused.py:4054–4056` declares:

```metal
threadgroup float smem[18];
threadgroup float tg[2304];
threadgroup float tg_res[2304];
```

Total:

\[
(18+2304+2304)\times4=18,504\text{ bytes}
\]

That exceeds the supplied 16 KB two-threadgroup occupancy threshold.

However, `fused.py:4201–4206` dispatches exactly one threadgroup for the entire operation.

Its more fundamental limitation is GPU underutilization.

Reducing shared memory below 16 KB without introducing additional independent work will have limited value.

The same caution applies to the router's single-thread top-8 extraction in `fused.py:2732–2755`.

---

# 4. Speculative verification roofline

## 4.1 The MoE deduplication benefit depends heavily on routing correlation

The active G13 implementation processes at most two routes per expert chunk.

See:

- `aosoa.py:1700–1709, 1798–1809`
- `aosoa.py:1981–1988, 2069–2080`

For independent, uniformly distributed top-8 routing across B tokens, expected unique experts per visit are:

\[
U(B)=128\left(1-(15/16)^B\right)
\]

The two-route chunk implementation requires approximately:

\[
P(B)=4B+32\left(1-(7/8)^B\right)
\]

effective expert-weight reads.

These are expectations under an illustrative routing model. Actual adjacent-token routing can be much more correlated.

### Estimated verification traffic at 16K, TQ4

| B | Expected unique experts | Useful GFLOPs | Current logical GB | Ideal shared-KV GB | Current traffic time at peak |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.0 | 11.91 | 1.817 | 1.817 | 9.08 ms |
| 2 | 15.5 | 23.83 | 2.720 | 2.410 | 13.60 ms |
| 3 | 22.5 | 35.74 | 3.589 | 2.966 | 17.94 ms |
| 4 | 29.1 | 47.66 | 4.427 | 3.487 | 22.14 ms |
| 5 | 35.3 | 59.57 | 5.239 | 3.975 | 26.20 ms |
| 6 | 41.1 | 71.49 | 6.028 | 4.433 | 30.14 ms |
| 7 | 46.5 | 83.40 | 6.796 | 4.863 | 33.98 ms |

The current logical model includes repeated KV scans per query. Some of those reads may be served by cache.

At B=6, perfect reuse of KV alone represents approximately **1.55 GB fewer logical reads**, equivalent to 7.76 ms of peak bandwidth.

The issue grows with context length.

### Additional AoSoA inefficiency

At B=7 the dedup implementation dispatches up to:

```text
56 potential experts × 4 route-pair slots = 224 slots
```

The illustrative active route-pair count is only 47.4.

Approximately 79% of the candidate slots return early.

They do relatively little work, so this does not imply a 79% runtime penalty.

A better implementation would compact route pairs directly inside the existing GPU router/dedup kernel in `fused.py:2682–2712`.

Dispatch a fixed upper bound of `8B` compact work descriptors with `grid.z=1`, avoiding CPU readback.

Retain the successful maximum-two-route compute kernel.

---

## 4.2 DSpark is more expensive than its 178.7 MB checkpoint suggests

`speculator.py:371–416` expands the recurrent projection to FP32 and creates a folded quantized head.

| Component | Approximate MB |
|---|---:|
| Original DSpark weights | 178.74 |
| Expanded recurrent projection | 15.73 |
| Folded affine Q4 head | 28.81 |
| Folded bias | 0.80 |
| **Bound resident drafter** | **224.08** |
| Default double-capacity draft KV buffers | 50.33 |

The comment claiming 26.4 MB for the folded head understates group-scale and bias storage.

More importantly, `speculator.py:514–574` executes the full three-layer, eight-position draft transformer and then calls the target's real vocabulary head.

The recurrent draft loop at `601–675` adds one folded-head pass per proposed token.

A rough K=5 principal-weight traffic budget is:

```text
Draft transformer layers      ~147 MB
Target LM head                 ~173 MB
Five folded-head reads         ~144 MB
Recurrent projections           ~16 MB
──────────────────────────────────────
                               ~480 MB
```

This excludes draft KV concatenation and activations.

The drafter is a substantial workload.

---

## 4.3 The controller frequently pays for drafts before deciding they are useful

**Locations**

- `speculator.py:1214–1289`
- `speculator.py:1443–1459`
- `rad1.py:516–560, 603–644`

The empirical controller already has most of the machinery required to choose a profitable width.

The current execution sequence frequently does this:

1. Determine maximum neural proposal length.
2. Execute the full neural draft.
3. Inspect confidence.
4. Discard some or all proposals.
5. Possibly run several ordinary target steps.

Low-confidence draft rounds that never reach verification also escape part of the controller's measured cost accounting.

### Recommended exact scheduling change

Choose the neural proposal length **before** `draft_round()` using the existing controller.

Track draft cost as:

\[
D(k)=D_\text{fixed}+kD_\text{marginal}
\]

That reflects the fixed eight-position transformer and the sequential recurrent head.

Maintain separate estimates for:

- Plain target cost by context bucket.
- Verification time by B.
- Neural draft cost.
- Lookup proposal cost.
- Effective emitted tokens.
- Discarded draft cost.
- Rollback cost.

Avoid charging time suspended at a streaming `yield` to GPU performance.

### Can speculation double long-context decode?

The relevant formula is:

\[
\text{Speedup}=
\frac{\mathbb{E}[\text{emitted tokens}]}
{(T_\text{verify}+T_\text{draft}+T_\text{rollback})/T_\text{plain}}
\]

Your current priors in `speculator.py:1091–1098` assign B=6 verification a ratio of 2.15 and drafting a ratio of 0.32.

Doubling throughput therefore requires:

\[
2(2.15+0.32)=4.94
\]

emitted tokens per cycle.

At an illustrative independent acceptance probability of 0.78:

\[
1+0.78+0.78^2+\cdots+0.78^5=3.52
\]

That gives approximately **1.43×**, before additional overhead.

A genuine 2× requires substantially better verification economics, exceptionally predictable workloads, or near-free lookup proposals.

I would retain the disabled chaining default until the controller can determine profitability before launching the additional work.

---

# 5. Prefill roofline

## 5.1 Mathematical work

For a cold prompt of length \(T\), assuming full prefill arithmetic and the normal 1,024-token local window:

\[
F(T)\approx
8.840872\times10^9T
+0.922\times10^9
+768\cdot1024\cdot48T
\]

plus:

\[
12288\left[
40\left(1024T-\frac{1024\cdot1023}{2}\right)
+8\frac{T(T+1)}{2}
\right]
\]

The relative projection term uses the full prefill tensor generated by `model.py:1487`.

| Prompt | Useful TFLOPs | Ideal compute time | Compute ceiling |
|---:|---:|---:|---:|
| 4,096 | 39.00 | 8.48 s | 483 tok/s |
| 8,192 | 79.90 | 17.37 s | 472 tok/s |
| 16,384 | 166.65 | 36.23 s | 452 tok/s |

Tail narrowing reduces the corresponding estimates to approximately 38.47, 78.85 and 164.56 TFLOPs.

These ceilings assume all work can achieve the supplied FP16 peak. The actual graph contains FP32 arithmetic, BF16 operations, scalar operations, nonlinearities and compressed representations.

### Current throughput versus target

| 4K throughput | Time | Required useful TFLOPS | Fraction of supplied peak |
|---:|---:|---:|---:|
| 70.8 | 57.85 s | 0.67 | 14.6% |
| 122.4 | 33.46 s | 1.17 | 25.3% |
| 150.1 | 27.29 s | 1.43 | 31.1% |
| 200 | 20.48 s | 1.90 | 41.4% |
| 250 | 16.38 s | 2.38 | 51.7% |
| 300 | 13.65 s | 2.86 | 62.1% |

200 tok/s is an attainable architectural objective.

300 tok/s would require exceptional sustained efficiency across a heterogeneous low-bit model, including substantial non-matrix work.

---

## 5.2 The hidden cost — Hundreds of gigabytes of weight expansion

Each of the three MoE projection tensors contains:

\[
128\times1152\times2304
=339,738,624\text{ FP16 elements}
\]

That equals:

\[
679,477,248\text{ bytes}
\]

All three projections per visit consume:

\[
2,038,431,744\text{ bytes}
\]

The current G13 implementation expands them independently for every visit of every chunk.

`model.py:1114–1153`

### Principal prefill traffic

Assuming 1,024-token chunks, full-width visits, and excluding the small final-tail adjustment:

| Prompt | Packed MoE reads | FP16 unpack writes | Unpack writes + one read + packed |
|---:|---:|---:|---:|
| 4K | 40.47 GB | 391.38 GB | 823.23 GB |
| 8K | 80.95 GB | 782.76 GB | 1.65 TB |
| 16K | 161.90 GB | 1.566 TB | 3.29 TB |

Even the optimistic 4K model spends 4.12 seconds of peak bandwidth on that traffic alone.

The real logical matrix-weight read volume is higher.

### MLX's actual `gather_mm` implementation

I checked the [MLX 0.32.5 Metal matmul implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/matmul.cpp#L2123-L2229).

The sorted right-hand-side gathered path already constructs grouped offsets and uses a Steel matrix kernel with:

```text
BM = 16
BN = 64
BK = 16
WM = 1
WN = 2
```

At 1,024 input tokens with top-8 routing:

```text
8192 routed rows / 128 experts
= 64 rows per expert on average
```

A balanced expert therefore requires four 16-row matrix tiles.

In the absence of effective cache reuse, the logical MoE FP16 weight reads can approach four times the expanded storage.

For a 4K prompt:

```text
Packed source reads             40 GB
Expanded weight writes         391 GB
Four tiled matrix reads      1,566 GB
────────────────────────────────────
                            ~1,997 GB
```

This is approximately 10 seconds at peak bandwidth before activation traffic.

It is not a measurement of physical DRAM traffic. Apple GPU caching can absorb some of the reuse.

It does identify a large optimization surface.

### Additional attention and relative-logit traffic

The BQ=32 prefill attention implementation in `fused.py:3133–3186` and `kv_tq4.py:1279–1340` processes query heads individually.

Estimated logical tiled KV reads:

| Prompt | Attention KV reads | FP32 `rel_logits` writes |
|---:|---:|---:|
| 4K | 63.2 GB | 19.3 GB |
| 8K | 148.2 GB | 38.7 GB |
| 16K | 359.2 GB | 77.3 GB |

This explains why sparse global attention is effectively neutral at 4K.

MoE dominates the current prefill economics.

---

## 5.3 Your top-K measurements reveal the actual optimization requirement

The three measurements are unusually useful.

| K | Time |
|---:|---:|
| 8 | 27.65 s |
| 6 | 23.92 s |
| 4 | 20.16 s |

They fit almost perfectly to:

\[
T(K)\approx12.67+1.8725K
\]

That gives:

```text
K-independent cost                12.67 s
K-dependent cost at K=8           14.98 s
```

The fixed component includes the all-expert unpack operation, dense projections, attention, message gates, convolution and other overheads.

The fitting does not isolate GEMM time exactly. It gives a strong empirical sensitivity estimate.

| Objective | Allowed total time | Required reduction from 27.65 s |
|---|---:|---:|
| 180 tok/s | 22.76 s | 4.89 s |
| 200 tok/s | 20.48 s | 7.17 s |
| 250 tok/s | 16.38 s | 11.27 s |
| 300 tok/s | 13.65 s | 14.00 s |

If you improve only the K-dependent component:

- 200 tok/s requires approximately a **48% reduction** in that component.
- 250 tok/s requires approximately a **75% reduction**.
- 300 tok/s requires approximately a **93% reduction**.

The useful MoE matrix arithmetic alone represents roughly 25.05 TFLOPs over 4K tokens, equivalent to 5.45 seconds at the supplied peak.

**A serious attempt at 250–300 tok/s must accelerate both the expert matrix multiplication and the fixed work.**

---

# 6. Why `prefill_mma.py` lost so badly

The measurements are entirely believable given the shader structure.

The approach is mathematically attractive. It removes a large intermediate tensor. The current implementation exchanges that memory for expensive repeated decoding, synchronization and register pressure.

## 6.1 MoE kernel anatomy

`prefill_mma.py:538–608, 750–785`

At the normal 1,024-token workload:

```text
Average rows/expert     64
NB8                      8
TILE_B                   64
Output rows/TG           64
K stride                 32
Threads/TG              128
SIMD groups               4
```

Each SIMD group owns a 16×64 output region.

Threadgroup storage:

| Storage | Bytes |
|---|---:|
| 4,096-entry FP16 LUT | 8,192 |
| Activation tile, padded stride 40 | 5,120 |
| Weight decode scratch | 2,048 |
| **Total** | **15,360** |

The kernel fits under the supplied 16 KB threshold.

It leaves only 1,024 bytes of room, considerably limiting additional double-buffering opportunities without changing the design.

### Register pressure

`prefill_mma.py:604–609`

```metal
simdgroup_matrix<float, 8, 8> acc0[NB8];
simdgroup_matrix<float, 8, 8> acc1[NB8];
```

At NB8=8:

```text
16 accumulator matrices
× 64 FP32 elements
÷ 32 lanes
= 32 FP32 accumulator elements per lane
```

That excludes:

- Bit reservoir.
- Eight decoded LUT indices.
- Weight fragments.
- Activation fragments.
- Address arithmetic.
- Alpha.
- Loop temporaries.

The compiler may spill registers or reduce resident SIMD groups.

I cannot establish spilling conclusively from source. That requires compiler or GPU-counter evidence.

---

## 6.2 The variable-rate decoding is directly on the MMA critical path

`prefill_mma.py:613–668`

Every K=32 iteration performs:

1. Cooperative activation copying.
2. Threadgroup barrier.
3. Variable-rate bit extraction.
4. Cross-lane reconstruction.
5. Eight dependent LUT accesses per lane.
6. Weight scratch writes.
7. SIMD-group barrier.
8. Four weight-fragment loads.
9. Transposed activation-fragment loads.
10. MMA instructions.
11. SIMD-group barrier.
12. Repeat the second K=16 half.
13. Threadgroup barrier.

For K=2,304:

```text
72 iterations × 2 TG barriers
= 144 threadgroup barriers

72 iterations × 4 SIMD barriers
= 288 SIMD-group barriers per SIMD group
```

For K=1,152 those counts halve.

The main problem is the absence of independent work between weight reconstruction and matrix consumption.

The next MMA operation must wait for a chain of dependent integer and memory instructions.

### Variable-rate branching

The variable-rate helper at `prefill_mma.py:148–190` contributes instruction overhead.

The rate is uniform for a given expert and threadgroup. Classic lane divergence is unlikely to be the principal culprit.

The more consequential problem is repeatedly executing rate-dependent decoding inside the K loop.

The standalone unpacker at `aosoa.py:2157–2186` selects a statically specialized implementation for each rate, then performs a compact decoding loop.

That is a materially better division of labor.

---

## 6.3 The weight layout is good for GEMV and awkward for MMA

The current AoSoA layout favors the existing SIMD-oriented decoder:

- Lanes cooperatively read packed words.
- Small groups reconstruct codebook indices.
- The GEMV kernels immediately accumulate against the activation.

The MMA implementation needs an intermediate tile suitable for `simdgroup_load`.

`prefill_mma.py:637–650` reconstructs the weights into threadgroup scratch and reads them back as fragments.

The original packed-weight loads appear reasonably coalesced.

The expensive part is their conversion into matrix-fragment-ready data.

I would not prioritize another packed-memory coalescing experiment without evidence that the source reads are the limiting stage.

---

## 6.4 The 64-row tile is particularly awkward for real expert distributions

`prefill_mma.py:750–771`

With 64 average routed rows, the kernel chooses a 64-row tile and a Z dimension of two.

Consider three experts:

| Routed rows | Result |
|---:|---|
| 32 | Half the maximum accumulator tile is useful |
| 64 | One full work tile, second candidate returns early |
| 65 | A second full weight decode is needed for one additional useful row |
| 128 | Two complete weight decodes |

The tail is masked in eight-row fragments, which limits wasted MMA arithmetic. It still requires another decoded weight traversal.

The average of 64 rows is insufficient to choose an efficient tile size for a skewed expert distribution.

The existing sorted MLX gather path handles this problem with smaller M tiles and a mature matrix implementation.

---

## 6.5 Dense fused MMA has an even worse amortization problem

`prefill_mma.py:249–345, 409–429`

For a 1,024-token chunk and 64-token tile:

\[
1024/64=16
\]

The dense fused kernel reconstructs the same packed weight matrix **16 times** across query tiles.

The baseline expands the matrix once and supplies it to MLX's optimized matrix multiplication.

This directly explains why a fused dense implementation can lose by 2× despite eliminating the expanded weight tensor.

It also explains why caching dense matrices across core passes helps, even if only modestly.

---

## 6.6 Fused MMA is numerically different from the baseline

The standalone unpacker applies per-row and per-pass scaling before conversion to half.

`aosoa.py:2125, 2136, 2180`

Conceptually:

\[
W_{ij}=\operatorname{FP16}(\alpha_i C_{ij})
\]

The fused MoE implementation applies alpha after accumulation.

`prefill_mma.py:595–597, 675–680`

Conceptually:

\[
Y_i=\alpha_i\sum_j X_jC_{ij}
\]

The baseline gather output also passes through FP16 before being converted to FP32, while the custom MMA output is FP32.

These calculations generally produce different floating-point results.

The 12/12 greedy match is encouraging. It is insufficient evidence of bit-exact equivalence.

### Verdict

Keep both fused MMA toggles disabled on G13.

I would stop optimizing these particular fused kernels until a fundamentally different decoding pipeline is available.

---

# 7. Peak RAM audit

## 7.1 The largest allocations are identifiable

The reported 9.51 GB peak is not mysterious once the full expert expansion and loop messages are included.

| Tensor or allocation | Shape | Size |
|---|---|---:|
| Decoder checkpoint | — | 5,493.6 MB |
| Local KV rings | 40 × 1024 × 8 × 128 × K/V FP16 | 167.8 MB |
| Global TQ4 KV at 4K | 8 × 4096 × 8 × 136 B | 35.7 MB |
| Convolution states | 48 × four states | 3.8 MB |
| Gate unpack | `[128,1152,2304]` FP16 | 679.5 MB |
| Up unpack | `[128,1152,2304]` FP16 | 679.5 MB |
| Down unpack | `[128,2304,1152]` FP16 | 679.5 MB |
| Full pass messages | `[1024,12,4,2304]` FP32 | 453.0 MB |
| **Principal subtotal** | | **8,192.3 MB** |
| Bound DSpark, when loaded | — | ~224.1 MB |
| Core dense cache, when enabled | 12 layers FP16 | 622.9 MB |

The subtotal is a potential overlapping allocation set, using the decoder checkpoint as a residence proxy.

It is not a claim that every allocation is simultaneously live at the measured peak.

### Other substantial temporary tensors

| Tensor | Source | MB |
|---|---|---:|
| Relative logits | `model.py:1487` | 100.66 |
| Routed activation `xs` | `model.py:1130` | 37.75 |
| Gate output FP32 | `model.py:1133–1135` | 37.75 |
| Up output FP32 | `model.py:1140–1142` | 37.75 |
| Intermediate FP32 | `fused.py:399–405` | 37.75 |
| Intermediate FP16 | `model.py:1144` | 18.87 |
| Down output FP32 | `model.py:1149–1151` | 75.50 |
| Inverse-routed down output FP32 | `model.py:1153` | 75.50 |
| Message source normalization | `model.py:1730–1731` | 18.87 |
| Three-gate message projection FP32 | `fused.py:3108–3113` | 56.62 |
| Four streamed taps | `model.py:2014–2017` | 18.87 |
| Each retained BF16 residual block | `[1024,2304]` | 4.72 |

Other sources include MLX graph lifetime, packed representation conversion, concatenation, matrix temporaries, basis operations and command-buffer completion.

The exact allocation responsible for every last byte of the remaining approximately 1.3 GB cannot be recovered from static source alone.

### Your measured results strongly validate this diagnosis

| Change | Calculated allocation | Measured peak difference |
|---|---:|---:|
| Remove expanded MoE matrices | 2.038 GB | 2.12 GB |
| Cache core dense matrices | 0.623 GB | 0.57 GB |

The agreement is excellent.

The fused MoE kernel has effectively demonstrated the maximum immediate memory savings available from removing those three matrices.

---

## 7.2 Python `del` does not guarantee Metal memory reuse

At `model.py:1132–1153`:

```python
wg = ...
gc = mx.gather_mm(...)
del wg
```

The lazy operation still depends on `wg`.

The allocation cannot necessarily be reused before the graph has finished consuming it.

The same applies to `wu`, `wd` and their associated operations.

At `model.py:1934, 1962–1964`, the G13 implementation explicitly calls `mx.eval(out_x)` after each sufficiently large visit.

A 4K prompt with four chunks therefore has **192 visit-level evaluations**.

The routing, sorting and expert selection have eliminated CPU extraction within the large-chunk MoE path. The overall prefill is not zero-synchronization.

Furthermore, the pressure mode at `model.py:1137–1138, 1146–1147` can introduce two additional evaluations per visit.

Increasing command-buffer size helps throughput but can extend overlapping allocation lifetimes. This trade-off is central to the RAM problem.

---

## 7.3 The three-pass architecture contains an unnecessary 453 MB tensor

This is one of the cleanest optimization opportunities in the entire repository.

`model.py:1725–1736`

```python
scores = ...
w = mx.softmax(scores, axis=-1)
out = w @ normed
return out.reshape(t, 12, 4, self.config.hidden_size)
```

Then:

```python
all_msgs = self._compute_pass_messages(prev_bs, prev_h)
```

`model.py:1982–1989`

The implementation creates all 48 message vectors for every token simultaneously.

However, examining the block-boundary schedule reveals that `prev_bs` contains one retained core block. Combined with `prev_h`, the attention has only **two source states**.

Thus the full tensor can be represented by:

| Representation | Size |
|---|---:|
| Two normalized source states | 18.87 MB |
| 48 × two softmax weights per token | 0.39 MB |
| Current layer's four materialized messages | 37.75 MB |
| **Total** | **57.01 MB** |

Compared with 452.98 MB currently materialized, the gross reduction is approximately **396 MB** including the retained normalized states, or **415 MB** if comparing only the message outputs.

The two source states and coefficients can be consumed directly by the existing message-preparation kernel.

### Why this is particularly attractive

- No expert-routing approximation.
- No reduction in attention context.
- No new quantization.
- No additional source attention computation.
- Potential savings in memory traffic as well as peak memory.

The current `all_msgs` reference also remains in scope through the coda at `model.py:1992–1993`. Its lifetime can be shortened independently.

Preserve the original FP32 operation order and validate bitwise equivalence.

---

# 8. Tier A — Exact optimization opportunities

I classify an optimization as Tier A when it can preserve the existing target arithmetic, quantized representation, routing, logical attention and reduction semantics. Actual bitwise equivalence still requires verification.

## A1. Replace full MoE expansion with output-row panels

**Highest-priority memory optimization.**

Change:

- `aosoa.py:2144–2192`
- `model.py:1114–1153`

The current implementation expands every output row of all 128 experts.

Instead, expand all experts for a small contiguous panel of output rows.

### Example panel dimensions

| Projection | Current | Proposed panel | Panel bytes |
|---|---|---|---:|
| Gate | `[128,1152,2304]` | `[128,192,2304]` | 113.25 MB |
| Up | `[128,1152,2304]` | `[128,192,2304]` | 113.25 MB |
| Down | `[128,2304,1152]` | `[128,384,1152]` | 113.25 MB |

The output dimensions remain multiples of 64.

Each panel receives exactly the same sorted expert assignment array.

The entire K dimension remains intact, preserving the matrix reduction structure.

```python
for output_panel in panels:
    weights = unpack_selected_rows(
        all_experts,
        output_panel,
        pass_id,
    )
    result = mx.gather_mm(
        xs,
        weights.swapaxes(-1, -2),
        rhs_indices=sorted_e,
        sorted_indices=True,
    )
```

This avoids:

- CPU expert-count extraction.
- Dynamic tensor dimensions based on GPU results.
- K-split partial reductions.
- The register-heavy MMA-integrated decoder.

Use two bounded scratch panels or equivalent dependency-controlled reuse.

Merely accumulating a Python list of lazy panel outputs could recreate the original peak. The implementation must ensure actual allocation reuse.

### Expected memory outcome

```text
Current three full matrices      2,038 MB
Two panel buffers                  226 MB
Potential reduction              1,812 MB
```

The performance risk is increased dispatch count and possible changes to MLX matrix tiling.

Start with 384-row gate/up panels and 768-row down panels if 192/384 proves too narrow. Those still cut the expansion working set dramatically.

**This is my preferred path to approximately 7.5 GB without the fused-MMA slowdown.**

---

## A2. Amortize the 8 KB LUT staging in the standalone unpacker

`aosoa.py:2161–2186`

The standalone unpacker loads an entire 4,096-entry FP16 LUT for each threadgroup, then processes four superblocks.

Per expert:

```text
Gate      162 threadgroups
Up        162 threadgroups
Down      324 threadgroups
──────────────────────────
Total     648 threadgroups
```

Across 128 experts:

\[
648\times128\times8192
=679,477,248\text{ bytes}
\]

That is approximately **679 MB of logical LUT staging per visit**, even though the source LUTs are frequently reused.

For 4K:

\[
679.5\text{ MB}\times192=130.46\text{ GB}
\]

Much of the underlying device-memory traffic can hit caches. The repeated device-to-threadgroup movement and instructions still exist.

### Proposed shader

Retain the specialized rate decoder.

Have each threadgroup load its LUT once and process multiple consecutive superblock groups.

```text
Current    4 superblocks/TG
Test       8, 12, 16 superblocks/TG
```

Keep the output stores coalesced and preserve the current alpha-before-FP16 conversion.

At 16 superblocks per threadgroup, logical LUT staging falls by 75%.

There is sufficient parallel work across 128 experts to experiment with significantly more per-threadgroup work.

This is more promising than embedding the LUT decoder into the matrix main loop again.

---

## A3. Improve grouped FP16 multiplication independently of unpacking

The measured top-K slope strongly implicates the routed computation.

The existing Steel gather kernel has BM=16.

I would prototype a specialized grouped FP16 matrix kernel with:

```text
BM = 32
BN = 64
BK = 32
```

For one copy of the two raw half-precision input tiles:

```text
A tile     32 × 32 × 2 = 2,048 B
B tile     64 × 32 × 2 = 4,096 B
Total                      6,144 B
```

Double buffering would require roughly 12,288 bytes before padding and auxiliary storage.

That is a much more favorable G13 SRAM budget than the 15,360-byte fused decoder, with room to overlap loads and computation.

A BM=32 kernel potentially halves the logical expert weight reads relative to BM=16 for well-populated experts.

Use the GPU CSR offsets and the same sorted routed activation matrix.

Different output tiling can remain exact if the underlying K reduction and rounding match the established reference. Otherwise classify the result as Tier B.

This is the highest-upside engineering bet for breaking 200 tok/s.

---

## A4. Combine gate and up intelligently

The proposed fused gate/up tensor:

```text
[128,2304,2304] FP16
```

occupies **1.359 GB**.

It contains exactly the same data as the current two 679 MB projections.

A single combined gather can reduce:

- Dispatch overhead.
- Duplicate activation reads.
- Some offset computation.
- Intermediate management.

It does not halve weight traffic.

Concatenating already-expanded gate and up matrices can make peak memory substantially worse.

### Better implementation

Modify the unpacker to write a combined output-row panel directly.

For example:

```text
192 gate rows
192 up rows
Combined output width = 384
```

Use one gathered multiplication, then send the two result views directly to the existing fused intermediate kernel.

The gate and up projections have independently coded experts. Their compressed values still require independent decoding.

I would combine this with A1, rather than ship a separate full-matrix concatenation optimization.

---

## A5. Eliminate unnecessary FP32 intermediate tensors

**Locations**

- `model.py:1133–1153`
- `fused.py:388–406`
- `fused.py:415–489`

The current baseline takes native FP16 gather results, expands them to FP32, then passes the expanded tensors to the custom kernels.

The shader can load half values and convert them to float in registers.

### Proposed changes

1. Accept FP16 gate and up results directly in the intermediate shader.
2. Convert to FP32 at the point of arithmetic.
3. Perform the existing transforms and nonlinearities unchanged.
4. Store FP16 intermediate values directly.
5. Accept the down result in FP16.
6. Apply `inv_order` inside the weighted inverse-basis kernel.

This removes several full-size conversion and reorder tensors.

Potential gross savings per visit include:

- 75.5 MB of expanded gate and up outputs.
- 37.7 MB of FP32 intermediate storage.
- 75.5 MB of expanded down output.
- 75.5 MB of inverse-routed FP32 storage.

The actual peak reduction will be smaller because these lifetimes vary.

This is an unusually attractive operation because the conversion can occur at precisely the same numerical boundary as today.

---

## A6. Exploit the loop across chunks, without caching all experts

The physical core is reused three times.

However, `model.py:723–727` shows per-pass expert row scaling.

Additionally, outputs and routing decisions change across passes.

Consequences:

- Reusing prior expert outputs is invalid.
- Caching fully scaled FP16 experts across passes is generally invalid without accounting for pass scaling.
- One complete FP16 expansion of the 12 physical core layers consumes approximately 24.46 GB.
- Expanding all physical experts consumes approximately 48.92 GB.

A full expert cache is unsuitable for your 32 GB target.

### Better opportunity — Process multiple chunks per weight expansion

The present order is effectively:

```text
Chunk 0 → all 48 visits
Chunk 1 → all 48 visits
Chunk 2 → all 48 visits
Chunk 3 → all 48 visits
```

A more ambitious implementation can pair chunks through a visit or a limited region of the execution graph, performing:

```text
Chunk 0 attention
Chunk 1 attention
Expand expert panel once
Apply panel to chunk 0 routes
Apply panel to chunk 1 routes
```

The sequential attention and convolution dependencies must remain intact.

A two-chunk expert reuse strategy could theoretically halve the current 391 GB of expanded MoE writes at 4K.

The difficulty is retaining additional chunk activations and maintaining the pass-message dependencies.

I would pursue this only after paneling and message streaming are working.

A smaller first experiment is a 2,048-token chunk with bounded expert scratch and streamed messages. The current 1,024-token limit exists partly to constrain memory. Removing the large allocations may make a larger chunk economically viable.

---

## A7. Fix the prefill router and short-convolution geometry

### Router

`fused.py:507–554`

The prefill shader assigns one thread to each expert and reads:

```metal
gate_w + tid * 2304
```

At a given input column, neighboring lanes access weights separated by 4,608 bytes.

Each lane performs a serial chain of 2,304 FMAs.

Transpose the stored router matrix once for this kernel:

```text
[128,2304] → [2304,128]
```

Neighboring lanes then read contiguous experts while preserving the serial FMA order within each expert.

Replace the single-thread eight-pass selection with a deterministic parallel maximum reduction that preserves the lowest-index tie rule.

### Short convolutions

`fused.py:609–618, 682–695`

Both prefill kernels iterate serially over T within each channel.

For K/V this exposes only approximately eight 128-thread threadgroups. The 2,304-channel operations expose approximately 18.

These are finite four-tap convolutions. Once the input activation exists, output rows can be computed in parallel.

Use a two-dimensional channel/time grid with a three-row halo for the previous state.

Only the final time tile writes the new convolution state.

Preserve existing FMA order, output casts and residual additions.

This is a comparatively low-risk way to reduce the fixed prefill cost.

---

# 9. Tier B — Precision and quantization opportunities

## B1. Transcoding to native MLX affine Q4

I would **not** replace the entire variable-rate expert arena with native affine Q4.

The storage calculation is decisive.

The 24 physical MoE layers contain approximately:

\[
24\times128\times3\times1152\times2304
=24.461\text{ billion weights}
\]

For affine Q4 with 64-element groups and FP16 scale/bias:

\[
0.5+\frac{4}{64}=0.5625\text{ bytes/weight}
\]

| Representation | MoE storage |
|---|---:|
| Existing variable-rate packed | 4.768 GB |
| Native Q4 affine, g64 | 13.759 GB |
| FP16 | 48.922 GB |

Replacing the expert representation would raise total decoder storage to approximately **14.49 GB**.

Keeping both representations would add approximately **13.76 GB**.

There is also an additional quantization error. The existing codebook representation cannot generally be converted exactly into affine Q4.

I checked the [MLX 0.32.5 gathered quantized matmul backend](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/quantized.cpp#L1880-L2005). It has a specialized sorted-RHS implementation, with the non-NAX path using 16×32×32 tiles. Its [dispatch conditions](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/quantized.cpp#L2260-L2287) suit the large routed batches here.

The API is legitimate. A speed advantage over the existing unpack-plus-FP16 path is unproven.

### The version worth testing

A bounded per-layer transcode:

```text
One layer's three native Q4 projections ≈ 573 MB
```

Or an offline cache of frequently reused experts under a strict byte budget.

However, performing variable-rate decode followed by affine requantization on every visit may cost more than the existing FP16 unpack.

I rank this below panelized exact FP16 gathered multiplication.

---

## B2. Compress local KV rings

The current 40 FP16 local rings permanently consume 167.77 MB.

Applying the same TQ4 format throughout would reduce that to:

\[
167.772\times136/512=44.56\text{ MB}
\]

Savings:

**123.21 MB per full cache.**

At peak bandwidth, this removes approximately 0.616 ms of principal reads per generated token.

The practical benefit can be larger if the existing implementation repeatedly modifies or copies the ring buffers.

### Total target KV capacity

| Context | All FP16 | Current global TQ4 | All TQ4 |
|---:|---:|---:|---:|
| 4K | 302.0 MB | 203.4 MB | 80.2 MB |
| 16K | 704.6 MB | 310.4 MB | 187.2 MB |
| 32K | 1.242 GB | 453.0 MB | 329.8 MB |
| 64K | 2.315 GB | 738.2 MB | 615.0 MB |
| 128K | 4.463 GB | 1.309 GB | 1.185 GB |

The larger opportunity is multi-session and checkpoint memory, where the savings multiply.

### Recommended approach

Start with a hybrid representation:

- Most recent 128 or 256 local tokens in FP16.
- Older local tokens in TQ4.
- Existing relative-position semantics.
- Direct packed attention with no chronological expansion.

For a 128-token FP16 tail, local storage becomes approximately 60 MB.

This preserves high-precision recent context while cutting local-ring memory by approximately 108 MB.

It is a Tier B experiment. Quantizing 40 local visits introduces much more repeated approximation than quantizing eight global visits.

I would require long-context retrieval, reasoning and code-quality tests before enabling it by default.

---

## B3. Replace selected BF16 matrix work with FP16-native MMA

`fused.py:3106–3113` uses BF16 matrix multiplication for message gating.

There are 24 message-gated visits per forward pass, each with three attention branches and one MLP branch.

On G13, a focused FP16 version is worth testing for:

- Message-gate down projections.
- Forget/gain projections.
- Relative/sink projection.
- Dynamic K/V convolution projection.

A candidate precision policy:

```text
Projection inputs      FP16
Projection weights     FP16
Accumulation           FP32
Residual and norm      FP32
Model output           BF16
```

Retain the original BF16 path for comparison.

This opportunity is bounded by the relatively small fraction of useful FLOPs in these projections, although their realized execution cost may be disproportionately high.

---

## B4. Historical TQ4 attention with improved reduction arithmetic

The default online attention performs recurrent max/denominator updates and exponentials for each key.

`kv_tq4.py:455–478`

A blocked online-softmax design can compute several attention scores, determine a block maximum, and perform fewer recurrent rescalings.

The existing `COASTLINE_TQ4_FAST` approach already explores tiled prefetch and fast exponentials.

I would not reactivate it unchanged.

The fundamentally different experiment is to combine:

- Pre-rotated queries.
- Multiple verification queries sharing decoded K/V.
- Blocked softmax.
- Explicitly bounded accumulator storage.
- Separate specialization for the historical region outside the relative band.

A changed reduction order makes this numerical-equivalence work.

---

# 10. Tier C — Algorithmic approximations

## C1. Adaptive expert count based on routing mass

Your current approximate top-K optimization has the strongest demonstrated speedup.

The implementation at `model.py:1052–1060` selects a smaller number of experts and restores the original total route mass.

The obvious next experiment is to vary K according to the routing distribution.

For each token:

\[
R_k=\frac{\sum_{i=1}^{k}w_i}
{\sum_{i=1}^{8}w_i}
\]

Possible experimental policy:

```text
Use K=4 when retained mass exceeds a high threshold.
Use K=6 for intermediate confidence.
Use K=8 for diffuse routing.
```

The difficulty is avoiding dynamic CPU readback.

A GPU route-compaction kernel could generate a bounded work array and corresponding expert offsets. The grouped multiplication would need to support the resulting valid row count without introducing host synchronization.

An easier first experiment is layer-specific routing:

- Full top-8 in the first and final layers.
- Full top-8 in the last core pass.
- Reduced routing in selected earlier passes.

The three-pass structure may allow later full-width passes to compensate for some earlier approximation.

That is a hypothesis requiring model-quality evaluation.

---

## C2. Sparse global attention for genuinely long prefill

After fixing causality, the sparse implementation should operate directly on compressed global KV.

Keep:

- Exact recent 1,024-token relative band.
- Sink tokens.
- Causally selected historical blocks.
- No reconstruction of the full FP16 cache.

At 4K, global attention is a small part of total prompt work.

At 32K–128K, its quadratic term becomes increasingly important.

This is where the engineering investment becomes defensible.

---

## C3. Pass-adaptive computation

The three-pass architecture invites an approximation that skips selected experts or computations on later passes when activations converge.

I would treat this as a research branch.

The recurrent core, message gates, pass-specific expert scaling and independent per-visit KV mean that skipping work can alter all downstream hidden states.

Blindly sharing KV between passes, reusing previously selected expert outputs, or deleting an entire pass would have a much higher quality risk than adaptive expert routing.

---

# 11. Recommended RAM architecture

The measured fused-MoE result offers a useful empirical starting point.

| Change | Estimated peak |
|---|---:|
| Current baseline | 9.51 GB |
| Reported fused MoE RAM-saving result | 7.39 GB |
| Stream pass messages | ~6.99 GB |
| Restore two bounded FP16 expert panels | ~7.22 GB |
| Reduce FP32 conversion temporaries | Potentially below 7.2 GB |

An independent calculation from the baseline gives:

```text
9.51 GB
− 1.81 GB panelized expert expansion savings
− 0.40 GB streamed message savings
───────────────────────────────────────────────
≈ 7.30 GB
```

Both approaches converge on approximately **7.2–7.4 GB**.

These calculations depend on tensor lifetimes and actual buffer reuse. They are projections, not measured peaks.

### I would change the loop-cache policy for memory-constrained execution

The core dense cache spends approximately 623 MB to save 0.37 seconds of 4K prefill.

That is a measured 1.4% gain.

It is reasonable on a machine with abundant headroom, but it consumes a substantial fraction of the remaining optimization budget when targeting 7 GB.

Disable it whenever a low active-memory target is configured.

The current headroom condition in `model.py:1779–1813` uses an estimated memory allowance and a fixed 2.5 GB margin. It does not provide a hard ceiling.

Likewise, `mx.set_cache_limit(2 GB)` limits reusable allocator cache behavior. It cannot prevent a live graph from requiring a larger working set.

### What makes 6.5 GB difficult

Starting with:

```text
Decoder                         5.494 GB
DSpark bound                    0.224 GB
Local and 4K global KV          0.203 GB
Convolution state               0.004 GB
────────────────────────────────────────
Principal resident state        5.925 GB
```

A 6.5 GB target leaves approximately 575 MB for:

- Expert scratch.
- Activations.
- Attention temporaries.
- Loop messages.
- Draft execution state.
- Allocator overhead.
- Any independent checkpoints.

It may be achievable with one panel, carefully managed lifetimes and a smaller chunk.

Maintaining 150+ tok/s under that constraint is substantially harder.

**I would adopt 7.25 GB as the first engineering acceptance target.**

---

# 12. Prioritized engineering roadmap

The rankings below combine expected benefit, implementation feasibility and ability to preserve exact target behavior. Speed estimates are hypotheses for prioritization, not additive forecasts.

| Rank | Engineering bet | Tier | Potential benefit | Feasibility |
|---:|---|---|---|---|
| 1 | Panelized FP16 expert expansion | A | 1.4–1.8 GB peak reduction | High |
| 2 | Stream pass messages and eliminate FP32 intermediates | A | 0.4–0.7 GB peak reduction, lower traffic | High |
| 3 | Virtual-append multi-query local attention | A | 15–35% faster long-context verification | Medium-high |
| 4 | Amortized LUT unpack + improved grouped FP16 GEMM | A/B | Main opportunity for 180–205+ prefill tok/s | Medium |
| 5 | Context-aware speculative scheduling before drafting | A | 10–30% on poorly scheduled workloads | High |
| 6 | Prepared TQ4 queries and shared multi-query global attention | A/B | 10–25% on attention-heavy workloads | Medium |
| 7 | Larger chunks or two-chunk expert reuse, parallel short-convs and router | A | Potentially material fixed-cost reduction | Medium |
| 8 | Hybrid TQ4 local rings | B | 108–123 MB per cache, multiplied across sessions | Medium |

## Phase 0 — Correctness before benchmarking

Fix:

- Local checkpoint aliasing.
- Warm-cache numerical fingerprint.
- Disk writer lifetime.
- Draft-tap generator closure.
- Sparse causality.
- Exact-reference arithmetic and benchmark accounting.

These changes belong ahead of the performance roadmap.

## Phase 1 — Reach the RAM target

Implement ranks 1 and 2.

Primary files:

```text
inkling2/aosoa.py
inkling2/model.py
inkling2/fused.py
warm_cache.py
qwen4/session.py
```

Acceptance targets:

- 4K prefill peak ≤7.5 GB.
- Preserve 1,024-token chunking.
- Preserve exact top-8 routing.
- Preserve at least the 148 tok/s uncached-dense baseline.
- Validate against the original FP16 gathered reference.

## Phase 2 — Make speculation economical at long context

Implement ranks 3, 5 and 6.

Primary files:

```text
inkling2/model.py
inkling2/fused.py
inkling2/kv_tq4.py
inkling2/speculator.py
rad1.py
```

The most important measurements will be per-width verification time, long-context plain time, draft time including discarded rounds, and actual emitted tokens per cycle.

## Phase 3 — Break 200 prefill tok/s

Implement ranks 4 and 7.

Primary files:

```text
inkling2/aosoa.py
inkling2/fused.py
inkling2/model.py
```

Keep `prefill_mma.py` available as a memory-saving experimental reference.

A production replacement should first demonstrate improved throughput on the standalone grouped matrix workload before integrating variable-rate decoding.

---

# 13. What I would benchmark next

I did not run these benchmarks. This is the minimum experiment set needed to resolve the remaining architectural uncertainty.

### Decode

Use the same retained target cache at:

```text
128
1,024
4,096
16,384
32,768
65,536
```

For each context, measure:

- Plain B=1.
- Forced target verification B=2 through B=7, without drafting.
- Neural drafting independently.
- Automatic speculative generation.
- FP16 versus TQ4.
- Cache-capacity growth steps separately.

Use identical token traces when comparing kernel implementations.

### Prefill

Measure the following representative 1,024-token components separately:

1. Expert unpack only.
2. Sorted `gather_mm` with already-expanded weights.
3. Intermediate basis and activation.
4. Down projection and inverse routing.
5. Attention.
6. Message gates.
7. Four short-convolution operations.

Use actual expert-routing distributions from the model.

The two most useful GPU-counter questions are:

- How much of the approximately 2 TB logical 4K expert traffic reaches system memory?
- How many SIMD groups are resident, and does `prefill_mma.py` spill registers?

Neither is inferable reliably from wall-clock timings alone.

For correctness, compare raw hidden states, logits, router selections, KV and convolution state at kernel transition boundaries. A short greedy continuation is a useful smoke test for a fixed implementation, but insufficient for certifying quantization or algorithmic quality.

---

# Final assessment

The existing optimization work has already captured several of the obvious Apple Silicon wins. I agree with leaving `COUNT_SORT`, `TQ4_FAST`, `RAD1_CHAIN`, and both current fused MMA kernels disabled by default on G13.

The next significant improvement requires changing how computation is scheduled and how long data remains resident.

**My strongest recommendations are:**

1. **Fix checkpoint correctness immediately.**
2. **Retain the proven MLX FP16 gathered matrix path while panelizing its weight expansion.**
3. **Replace the 453 MB materialized loop-message tensor with its two-state representation.**
4. **Eliminate sequential per-query local-ring attention during verification.**
5. **Develop a better grouped FP16 matrix kernel independently from variable-rate decoding.**

I consider **approximately 7.25 GB peak at roughly existing prefill speed** the most compelling near-term target.

**200 tok/s exact prefill** is a serious and worthwhile next objective. Achieving it requires recovering approximately seven seconds from the current 4K execution, most likely through a combination of more efficient grouped multiplication and reduced fixed overhead.

**Doubling long-context decode** is defensible as a research goal. The available evidence does not yet justify promising it. The strongest route is efficient multi-query verification with shared historical KV and profitable draft scheduling, combined with a rigorously matched plain-decode baseline.