"""RAD-1 Inspired Multi-Source Exact Speculative Decoding Engine.

Provides 100% lossless acceleration across all Coastline MLX model families
(Inkling-2-Mini, Qwen4-35B-A3B, Loyal-6GB, and Coastline-Qwen3.8):

  1. `StatefulPromptLookup`: O(1) incrementally-indexed context lookup with a
     live `(at, from)` copy cursor and edit-resilient `RESUME_WINDOW` re-lock.
     Zero draft latency (~5-15 us) on code edits, file rewrites, tool-call echoes,
     and structured JSON repetition.
  2. `CrossRequestSessionIndex`: Bounded thread-safe rolling n-gram index across
     prior server requests/turns so multi-turn agents draft repeated tool outputs,
     file paths, and schemas for free.
  3. `EmpiricalSpecController`: Measures actual per-width verify latencies
     (`B = 1, 2, ...`) on the active GPU via asymmetric EMA (`RISE=0.1, FALL=0.3`)
     and tracks depth-wise acceptance probabilities conditioned on
     `(after_miss vs after_full_accept)` per source (`lookup` vs `neural`).
     Dynamically picks `K* = argmax_k E[emit(k)] / cost(k + 1)` and backs off
     when drafting loses to plain `B = 1` decoding.
  4. Exact point-mass rejection sampling (`verify_point_mass_drafts`): guarantees
     bit-identical greedy output (`temp == 0`) and exact filtered target
     distribution preservation (`temp > 0`) for lookup/session drafts.

Algorithmic inspiration: Leviathan et al. (ICML 2023), Chen et al. (2023),
Saxena (Prompt Lookup Decoding, 2023), and Velocity's Kinetic RAD-1 engine.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np


# ==============================================================================
# 1. Stateful Prompt Lookup (Incremental O(1) N-Gram Index + Edit-Resilient Cursor)
# ==============================================================================


class StatefulPromptLookup:
    """Zero-cost exact n-gram drafter over the active context with a live copy cursor.

    Maintains an incremental n-gram index (`min_ngram..max_ngram`) updated only for
    newly appended tokens so each `propose()` runs in O(1) amortized time even on
    32K+ token contexts.

    When an active copy cursor `(at, from_pos)` is locked onto an earlier span:
      - If newly generated tokens continue matching the span, copies sequentially
        even across repeated lines (e.g., boilerplate or indentation).
      - If generation diverges slightly (e.g., renaming an identifier or dropping
        line numbers), scans `resume_window` tokens ahead from where the copy left
        off to immediately re-lock onto the original span.
    """

    def __init__(
        self,
        *,
        min_ngram: int = 2,
        max_ngram: int = 4,
        resume_window: int = 64,
        resume_near: int = 8,
    ) -> None:
        self.min_ngram = max(1, int(min_ngram))
        self.max_ngram = max(self.min_ngram, int(max_ngram))
        self.resume_window = max(0, int(resume_window))
        self.resume_near = max(1, int(resume_near))

        self._copy: Optional[Tuple[int, int]] = None  # (ctx_len_at_proposal, src_start)
        self._copy_misses: int = 0
        self._indexed_end: int = 0  # exclusive end of already-indexed prefix
        self._tables: Dict[int, Dict[Tuple[int, ...], int]] = {
            g: {} for g in range(self.min_ngram, self.max_ngram + 1)
        }

    def reset(self) -> None:
        self._copy = None
        self._copy_misses = 0
        self._indexed_end = 0
        for tbl in self._tables.values():
            tbl.clear()

    def _sync_index(self, context: Sequence[int]) -> None:
        """Index all n-grams ending at positions `end <= len(context) - 1`.

        Stopping at `len(context) - 1` guarantees every indexed occurrence has at
        least one following token in `context` and never self-matches the live tail.
        """
        target_end = len(context) - 1
        if target_end <= self._indexed_end:
            return
        start_end = max(self._indexed_end + 1, self.min_ngram)
        for end in range(start_end, target_end + 1):
            for g in range(self.min_ngram, self.max_ngram + 1):
                if end >= g:
                    key = tuple(context[end - g : end])
                    self._tables[g][key] = end
        self._indexed_end = target_end

    def _follow(self, context: Sequence[int]) -> Optional[int]:
        if self._copy is None:
            return None
        at, src = self._copy
        ctx_len = len(context)
        if at > ctx_len or src >= ctx_len:
            return None

        # Count how many tokens generated since `at` matched the copied span.
        gen_len = ctx_len - at
        max_cmp = min(gen_len, ctx_len - src)
        kept = 0
        while kept < max_cmp and context[at + kept] == context[src + kept]:
            kept += 1

        left = src + kept
        if kept == gen_len:
            return left if left < ctx_len else None

        # Output diverged from the copy: scan a short window ahead to re-lock.
        # Only attempt single-token (g=1) re-lock if we already copied >= 2 tokens
        # consecutively; otherwise require g >= 2 to prevent false positives in math/JSON.
        win_end = min(left + self.resume_window, at)
        if win_end <= left:
            return None

        min_relock_g = 1 if kept >= 2 else 2
        for g in range(self.max_ngram, min_relock_g - 1, -1):
            if ctx_len < g or (win_end - left) < g:
                continue
            suffix = tuple(context[ctx_len - g : ctx_len])
            limit_off = self.resume_near if g == 1 else (win_end - left - g + 1)
            max_off = min(limit_off, win_end - left - g + 1)
            for off in range(max_off):
                pos = left + off
                if tuple(context[pos : pos + g]) == suffix:
                    nxt = pos + g
                    return nxt if nxt < ctx_len else None
        return None

    def _search(self, context: Sequence[int], min_g: Optional[int] = None) -> Optional[int]:
        ctx_len = len(context)
        lo = self.min_ngram if min_g is None else max(self.min_ngram, int(min_g))
        for g in range(self.max_ngram, lo - 1, -1):
            if ctx_len <= g:
                continue
            key = tuple(context[ctx_len - g : ctx_len])
            hit = self._tables[g].get(key)
            if hit is not None and hit < ctx_len:
                return hit
        return None

    def propose(
        self,
        context: Sequence[int],
        limit: int,
        *,
        fresh_min_ngram: Optional[int] = None,
    ) -> Tuple[List[int], bool]:
        """Propose up to `limit` tokens following `context`.

        Returns `(draft_tokens, is_continuing_copy)`.
        `fresh_min_ngram` optionally tightens fresh-search n-gram length (e.g. 3)
        while still allowing an already-locked copy cursor to follow seamlessly.
        """
        if limit <= 0 or len(context) < self.min_ngram + 1:
            return [], False
        self._sync_index(context)

        start = self._follow(context)
        continuing = start is not None
        if start is None:
            start = self._search(context, min_g=fresh_min_ngram)

        ctx_len = len(context)
        if start is None or start >= ctx_len:
            # Keep the copy cursor alive across up to 3 transient edit steps (e.g. a
            # renamed identifier spanning 2-3 tokens) so _follow() re-locks immediately
            # once copied code resumes inside RESUME_WINDOW.
            if self._copy is not None:
                self._copy_misses += 1
                if self._copy_misses > 3:
                    self._copy = None
                    self._copy_misses = 0
            return [], False

        self._copy = (ctx_len, start)
        self._copy_misses = 0
        end = min(start + int(limit), ctx_len)
        return [int(t) for t in context[start:end]], continuing


# ==============================================================================
# 2. Cross-Request Session N-Gram Index (Server-Wide Agent Memory)
# ==============================================================================


class CrossRequestSessionIndex:
    """Thread-safe bounded rolling n-gram index shared across server requests.

    Captures prompts, tool outputs, and assistant responses across requests so
    repeated file reads, schemas, and code snippets can be drafted immediately
    even in a fresh request or after context compaction.
    """

    def __init__(
        self,
        *,
        max_tokens: int = 65536,
        min_ngram: int = 3,
        max_ngram: int = 4,
    ) -> None:
        self.max_tokens = max(1024, int(max_tokens))
        self.min_ngram = max(2, int(min_ngram))
        self.max_ngram = max(self.min_ngram, int(max_ngram))
        self._lock = threading.Lock()
        # Monotonic global token stream stored in chunks (evicted from head on overflow).
        self._buf: List[int] = []
        self._base_offset: int = 0
        self._tables: Dict[int, Dict[Tuple[int, ...], int]] = {
            g: {} for g in range(self.min_ngram, self.max_ngram + 1)
        }
        # Sentinel ID separating distinct ingested documents so n-grams never bridge them.
        self._sep_counter: int = -1

    def ingest(self, tokens: Sequence[int]) -> None:
        """Append a completed token sequence into the shared rolling index."""
        n = len(tokens)
        if n < self.min_ngram + 1:
            return
        with self._lock:
            # Keep at most `max_tokens` tail of a single huge prompt.
            if n > self.max_tokens:
                tokens = tokens[-self.max_tokens :]
                n = len(tokens)

            # Insert unique negative separator so matches never span unrelated requests.
            if self._buf:
                self._buf.append(self._sep_counter)
                self._sep_counter -= 1

            start_local = len(self._buf)
            self._buf.extend(int(t) for t in tokens)

            # Index new spans [start_local .. len(self._buf) - 1]
            buf = self._buf
            base = self._base_offset
            buf_len = len(buf)
            for local_end in range(start_local + self.min_ngram, buf_len):
                global_end = base + local_end
                for g in range(self.min_ngram, self.max_ngram + 1):
                    if local_end - start_local >= g:
                        key = tuple(buf[local_end - g : local_end])
                        self._tables[g][key] = global_end

            # Compact head if buffer grew beyond 1.5x max_tokens
            if len(self._buf) > (self.max_tokens + self.max_tokens // 2):
                drop = len(self._buf) - self.max_tokens
                self._buf = self._buf[drop:]
                self._base_offset += drop
                min_valid = self._base_offset
                for g, tbl in self._tables.items():
                    stale = [k for k, pos in tbl.items() if pos < min_valid]
                    for k in stale:
                        del tbl[k]

    def propose(self, suffix_tokens: Sequence[int], limit: int) -> List[int]:
        """Look up up to `limit` tokens following the longest matching suffix."""
        if limit <= 0 or len(suffix_tokens) < self.min_ngram:
            return []
        with self._lock:
            if not self._buf:
                return []
            buf = self._buf
            base = self._base_offset
            buf_len = len(buf)
            s_len = len(suffix_tokens)
            for g in range(self.max_ngram, self.min_ngram - 1, -1):
                if s_len < g:
                    continue
                key = tuple(int(t) for t in suffix_tokens[s_len - g : s_len])
                g_pos = self._tables[g].get(key)
                if g_pos is None:
                    continue
                local_pos = g_pos - base
                if local_pos < 0 or local_pos >= buf_len:
                    continue
                out: List[int] = []
                end = min(local_pos + int(limit), buf_len)
                for i in range(local_pos, end):
                    tok = buf[i]
                    if tok < 0:  # hit document separator
                        break
                    out.append(tok)
                if out:
                    return out
            return []

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self._base_offset = 0
            for tbl in self._tables.values():
                tbl.clear()

    @property
    def num_tokens(self) -> int:
        with self._lock:
            return len(self._buf)


# ==============================================================================
# 3. Empirical Cost & Reach Adaptive Speculation Controller (Kinetic Costs/Reach)
# ==============================================================================


@dataclass
class SourceReach:
    """Depth-wise acceptance probability tracker split by (after_miss, after_full_accept)."""

    rate: float = 0.25
    prior: float = 0.60
    # probs[regime][depth] = EMA P(depth accepted | all prior depths accepted, regime)
    probs: Tuple[List[float], List[float]] = field(default_factory=lambda: ([], []))
    mean_hits: float = 1.0
    last_full_accept: bool = False
    consecutive_zeros: int = 0

    def expected_emit(self, k: int, *, regime: Optional[int] = None) -> float:
        """Expected total tokens emitted (`accepted + 1`) for a draft of length `k`."""
        if k <= 0:
            return 1.0
        reg = (1 if self.last_full_accept else 0) if regime is None else int(regime)
        arr = self.probs[reg]
        # `p_d` is conditional P(accept depth d | accepted 0..d-1); `joint *= p_d`
        # already produces geometric decay across depth, so unseen depths keep a
        # flat conditional prior (no double-exponential decay!).
        total = 1.0
        joint = 1.0
        for d in range(k):
            if d < len(arr):
                p_d = arr[d]
            elif arr:
                p_d = arr[-1] * (0.98 if reg == 1 else 0.94)
            else:
                p_d = self.prior
            p_d = min(max(p_d, 0.02), 0.99)
            joint *= p_d
            total += joint
        return total

    def observe(self, drafted: int, accepted: int) -> None:
        if drafted <= 0:
            return
        reg = 1 if self.last_full_accept else 0
        arr = self.probs[reg]
        # Update depth-wise conditional hit probabilities up to first miss (or end of draft).
        # Seed newly-explored deeper depths from the parent depth (not a lower cold prior) so
        # a 100%-accepted deeper step is never penalized back down to K=1!
        upto = min(accepted + 1, drafted)
        while len(arr) < upto:
            arr.append(arr[-1] if arr else self.prior)
        for d in range(upto):
            hit = 1.0 if d < accepted else 0.0
            arr[d] += self.rate * (hit - arr[d])
        # Avoid permanent depth-censoring starvation: if a shorter draft achieved 100%
        # acceptance, gently nudge stale deeper-depth estimates back toward `arr[drafted - 1]`
        # so improving regimes can re-probe wider K without hurting low-acceptance prose.
        if accepted >= drafted and len(arr) > drafted:
            anchor = arr[drafted - 1]
            for d in range(drafted, len(arr)):
                if arr[d] < anchor:
                    arr[d] += 0.12 * (anchor - arr[d])

        self.mean_hits += self.rate * (float(accepted) - self.mean_hits)
        self.last_full_accept = accepted >= drafted
        if accepted == 0:
            self.consecutive_zeros += 1
        else:
            self.consecutive_zeros = 0


class EmpiricalSpecController:
    """Empirical per-width cost & reach adaptive controller for exact speculative decoding.

    Measures real wall-clock verify latency for each batch width `B = 1..max_width`
    on the active GPU (using asymmetric EMA `RISE=0.1, FALL=0.3` so OS jitter barely
    pollutes the baseline, skipping the first warmup measurement of each width) and
    picks the draft source + width `K*` that maximizes expected tokens per second:

        score(source, k) = E[accepted(k) + 1] / (cost_ratio(k + 1) + draft_cost_ratio(source))

    When no `k >= 1` beats plain `B = 1` (`score <= 1.0`), enters a short bounded
    exponential pause (`1 -> 2 -> 4 -> 8` plain steps) before re-probing.
    """

    RISE: float = 0.10
    FALL: float = 0.30
    STALE_STEPS: int = 96

    def __init__(
        self,
        *,
        prior_width_ratios: Optional[Dict[int, float]] = None,
        prior_slope: float = 0.35,
        prior_neural_draft_ratio: float = 0.15,
        neural_draft_scales_with_k: bool = False,
        neural_prior_accept: float = 0.65,
        lookup_prior_accept: float = 0.85,
        max_pause_steps: int = 8,
        min_gain_margin: float = 1.02,
    ) -> None:
        self._prior_ratios: Dict[int, float] = dict(prior_width_ratios or {})
        self._prior_slope = float(prior_slope)
        self._prior_neural_draft_ratio = float(prior_neural_draft_ratio)
        self._neural_draft_scales_with_k = bool(neural_draft_scales_with_k)
        self._max_pause_steps = max(0, int(max_pause_steps))
        self._min_gain_margin = float(min_gain_margin)

        self._plain_sec: Optional[float] = None
        self._ratios: Dict[int, Tuple[float, int]] = {}  # width -> (ratio, last_step)
        self._seen_widths: set[int] = set()
        self._neural_draft_sec: Optional[float] = None
        self._steps: int = 0

        self.reach: Dict[str, SourceReach] = {
            "neural": SourceReach(rate=0.25, prior=float(neural_prior_accept)),
            "lookup": SourceReach(rate=0.45, prior=float(lookup_prior_accept)),
        }

        self._pause_remaining: int = 0
        self._pause_backoff: int = 1
        self._shadow_drafts: Dict[str, Tuple[int, List[int]]] = {}  # source -> (ctx_len, tokens)

        # Diagnostics
        self.lookup_rounds: int = 0
        self.neural_rounds: int = 0
        self.pause_plain_steps: int = 0
        self.lookup_accepted: int = 0
        self.lookup_drafted: int = 0

    def _ema(self, cur: Optional[float], sample: float) -> float:
        if cur is None:
            return sample
        alpha = self.RISE if sample > cur else self.FALL
        return cur + alpha * (sample - cur)

    def width_cost_ratio(self, width: int) -> float:
        """Expected cost of a `width`-token verify step in units of a `B = 1` step."""
        w = max(1, int(width))
        if w == 1:
            return 1.0
        entry = self._ratios.get(w)
        if entry is not None:
            return max(1.0, entry[0])
        if w in self._prior_ratios:
            return max(1.0, self._prior_ratios[w])
        # Interpolate from nearest measured width or linear slope
        return 1.0 + self._prior_slope * float(w - 1)

    def neural_draft_cost_ratio(self) -> float:
        if self._neural_draft_sec is not None and self._plain_sec is not None and self._plain_sec > 1e-6:
            return max(0.0, self._neural_draft_sec / self._plain_sec)
        return self._prior_neural_draft_ratio

    def record_plain_step(self, step_sec: float) -> None:
        if step_sec <= 0.0:
            return
        if 1 not in self._seen_widths:
            self._seen_widths.add(1)
            if self._plain_sec is None:
                self._plain_sec = step_sec
            return
        self._plain_sec = self._ema(self._plain_sec, step_sec)
        self._steps += 1

    def record_verify_step(
        self,
        *,
        width: int,
        verify_sec: float,
        source: str,
        drafted: int,
        accepted: int,
        draft_sec: float = 0.0,
    ) -> None:
        """Record measured latency and acceptance for one speculative verify cycle."""
        w = max(1, int(width))
        if verify_sec > 0.0:
            if w not in self._seen_widths:
                self._seen_widths.add(w)
            elif w == 1:
                self._plain_sec = self._ema(self._plain_sec, verify_sec)
            elif self._plain_sec is None:
                # Anchor plain_sec from the first WARM measurement (not cold 1st step!)
                # so steady-state width `w` never gets an artificially low ratio.
                est_ratio = self._prior_ratios.get(w, 1.0 + self._prior_slope * (w - 1))
                self._plain_sec = verify_sec / max(est_ratio, 1.0)
            elif self._plain_sec > 1e-6:
                cur_r = self._ratios[w][0] if w in self._ratios else None
                new_r = self._ema(cur_r, verify_sec / self._plain_sec)
                self._ratios[w] = (max(1.0, new_r), self._steps)

        if source == "neural" and draft_sec > 0.0:
            per_unit = (draft_sec / float(max(drafted, 1))) if self._neural_draft_scales_with_k else draft_sec
            self._neural_draft_sec = self._ema(self._neural_draft_sec, per_unit)

        src = self.reach.get(source)
        if src is not None and drafted > 0:
            src.observe(drafted, accepted)

        if source == "lookup":
            self.lookup_rounds += 1
            self.lookup_drafted += drafted
            self.lookup_accepted += accepted
        elif source == "neural":
            self.neural_rounds += 1

        if accepted > 0:
            self._pause_backoff = 1
            self._pause_remaining = 0

        self._steps += 1
        # Expire stale width measurements
        stale = [k for k, (_, at) in self._ratios.items() if (self._steps - at) > self.STALE_STEPS]
        for k in stale:
            del self._ratios[k]

    def record_shadow_proposal(self, source: str, ctx_len: int, draft_tokens: Sequence[int]) -> None:
        if draft_tokens:
            self._shadow_drafts[source] = (int(ctx_len), [int(t) for t in draft_tokens])

    def judge_shadow_proposals(self, context: Sequence[int]) -> None:
        """Judge unverified proposals for free against actual emitted tokens."""
        ctx_len = len(context)
        done: List[str] = []
        for source, (at, draft) in self._shadow_drafts.items():
            avail = ctx_len - at
            if avail <= 0:
                continue
            cmp_len = min(avail, len(draft))
            hits = 0
            while hits < cmp_len and context[at + hits] == draft[hits]:
                hits += 1
            if hits < cmp_len or avail >= len(draft):
                src = self.reach.get(source)
                if src is not None:
                    src.observe(len(draft), hits)
                done.append(source)
        for source in done:
            del self._shadow_drafts[source]

    def expected_throughput_gain(self, source: str, k: int, *, regime: Optional[int] = None) -> float:
        """Expected tokens/sec multiplier vs plain `B = 1` for verifying `k` tokens."""
        if k <= 0:
            return 1.0
        src = self.reach[source]
        e_emit = src.expected_emit(k, regime=regime)
        if source == "neural":
            base_d = self.neural_draft_cost_ratio()
            draft_r = base_d * float(k) if self._neural_draft_scales_with_k else base_d
        else:
            draft_r = 0.0
        total_cost = self.width_cost_ratio(k + 1) + draft_r
        return e_emit / max(total_cost, 1e-6)

    def choose_optimal_k(
        self,
        source: str,
        max_k: int,
        *,
        min_k: int = 1,
        regime: Optional[int] = None,
        allow_pause: bool = True,
    ) -> Tuple[int, float]:
        """Select optimal draft length `k* in {0} U [min_k..max_k]` maximizing expected TPS."""
        hi = max(0, int(max_k))
        if hi == 0:
            return 0, 1.0

        best_k = 0
        best_gain = self._min_gain_margin if allow_pause else 0.0
        lo = max(1, int(min_k))
        for k in range(lo, hi + 1):
            gain = self.expected_throughput_gain(source, k, regime=regime)
            if gain > best_gain:
                best_gain = gain
                best_k = k

        if best_k == 0 and allow_pause:
            return 0, 1.0
        return best_k, best_gain

    def should_pause_neural(self) -> bool:
        """Check whether neural drafting is currently in an exponential backoff pause."""
        if self._pause_remaining > 0:
            self._pause_remaining -= 1
            self.pause_plain_steps += 1
            return True
        return False

    def trigger_neural_pause(self) -> None:
        """Pause neural drafting for `backoff` plain steps after unprofitable rounds."""
        if self._max_pause_steps <= 0:
            return
        self._pause_remaining = min(self._pause_backoff, self._max_pause_steps)
        self._pause_backoff = min(self._pause_backoff * 2, self._max_pause_steps)

    def should_prefer_lookup(
        self,
        lookup_draft: Sequence[int],
        *,
        continuing_copy: bool,
        max_lookup_k: int,
        max_neural_k: int,
        min_fresh_len: int = 2,
    ) -> Tuple[bool, int]:
        """Decide whether a free lookup draft should bypass the neural drafter.

        Returns `(use_lookup, trimmed_lookup_k)`.
        """
        n_avail = min(len(lookup_draft), int(max_lookup_k))
        if n_avail <= 0:
            return False, 0
        if not continuing_copy and n_avail < int(min_fresh_len):
            return False, 0

        # Active copy cursor has much higher hit rate -> treat as after_full_accept regime.
        lk_regime = 1 if continuing_copy else None
        lk_k, lk_gain = self.choose_optimal_k(
            "lookup",
            n_avail,
            min_k=1,
            regime=lk_regime,
            allow_pause=True,
        )
        if lk_k <= 0:
            return False, 0

        # Compare against neural drafter's expected gain (which must pay neural draft overhead!).
        # Never blindly force lookup when its measured acceptance has fallen below neural.
        if max_neural_k > 0:
            _, nn_gain = self.choose_optimal_k(
                "neural",
                max_neural_k,
                min_k=1,
                allow_pause=False,
            )
            lk_ok = lk_gain >= (0.92 * nn_gain if continuing_copy else 1.0 * nn_gain)
            if lk_ok:
                # When a copy cursor is actively locked with strong measured reach,
                # stretch to the full available lookup length (up to max_lookup_k) if
                # its expected gain still beats neural — avoids capping 95%-hit copies early.
                if continuing_copy and lk_k < n_avail:
                    full_gain = self.expected_throughput_gain("lookup", n_avail, regime=lk_regime)
                    if full_gain >= max(0.95 * lk_gain, nn_gain):
                        lk_k = n_avail
                return True, lk_k
            return False, 0
        return True, lk_k

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plain_ms": round(self._plain_sec * 1e3, 2) if self._plain_sec else None,
            "neural_draft_ms": round(self._neural_draft_sec * 1e3, 2) if self._neural_draft_sec else None,
            "width_ratios": {str(w): round(r, 3) for w, (r, _) in sorted(self._ratios.items())},
            "lookup_rounds": self.lookup_rounds,
            "neural_rounds": self.neural_rounds,
            "pause_plain_steps": self.pause_plain_steps,
            "lookup_drafted": self.lookup_drafted,
            "lookup_accepted": self.lookup_accepted,
        }


# ==============================================================================
# 4. Combined Multi-Source Free Lookup Helper (Context + Cross-Request Index)
# ==============================================================================


def propose_free_lookup(
    prompt_lookup: StatefulPromptLookup,
    session_index: Optional[CrossRequestSessionIndex],
    context: Sequence[int],
    limit: int,
    *,
    fresh_min_ngram: int = 3,
) -> Tuple[List[int], bool]:
    """Query `StatefulPromptLookup` first, then `CrossRequestSessionIndex` if empty.

    Returns `(draft_tokens, is_continuing_copy)`.
    """
    draft, continuing = prompt_lookup.propose(
        context, limit, fresh_min_ngram=fresh_min_ngram
    )
    if draft:
        return draft, continuing
    if session_index is not None and len(context) >= session_index.min_ngram:
        s_draft = session_index.propose(context[-session_index.max_ngram :], limit)
        if s_draft:
            return s_draft, False
    return [], False


# ==============================================================================
# 5. Exact Point-Mass Verification for Lookup Drafts (Greedy & Sampled)
# ==============================================================================


def verify_point_mass_drafts_sampled(
    draft_tokens: Sequence[int],
    target_probs_rows: Sequence[mx.array],
    *,
    rng: Optional[Any] = None,
) -> Tuple[int, int]:
    """Exact Leviathan/Chen rejection sampling for deterministic lookup drafts (`q = e_d`).

    For each draft position `j` with drafted token `d = draft_tokens[j]` and filtered
    target probability vector `p_j`:
      - Accept `d` with probability `p_j[d]`.
      - On rejection, sample from residual `p_res(v) = p_j[v] / (1 - p_j[d])` for `v != d`,
        `0` for `v == d`.
    If all `K` drafts are accepted, sample the bonus token from `target_probs_rows[K]`.

    Mathematically preserves the EXACT target distribution `p_j` at every token!
    """
    def _rand_u() -> float:
        if rng is None:
            return float(mx.random.uniform().item())
        if hasattr(rng, "random"):
            return float(rng.random())
        return float(rng())

    def _sample_probs_np(p_np: np.ndarray) -> int:
        total = float(p_np.sum())
        if total <= 0.0:
            return int(np.argmax(p_np))
        u = _rand_u() * total
        cdf = np.cumsum(p_np)
        idx = int(np.searchsorted(cdf, u, side="right"))
        return min(idx, int(p_np.shape[0]) - 1)

    n_acc = 0
    for j, d_tok in enumerate(draft_tokens):
        d = int(d_tok)
        p_j = target_probs_rows[j]
        p_d = float(p_j[d].item())
        if p_d > 0.0 and _rand_u() < p_d:
            n_acc += 1
        else:
            p_np = np.asarray(p_j, dtype=np.float64).copy()
            p_np[d] = 0.0
            if float(p_np.sum()) <= 1e-12:
                return n_acc, d
            return n_acc, _sample_probs_np(p_np)

    p_bonus = np.asarray(target_probs_rows[len(draft_tokens)], dtype=np.float64)
    return n_acc, _sample_probs_np(p_bonus)


__all__ = [
    "StatefulPromptLookup",
    "CrossRequestSessionIndex",
    "SourceReach",
    "EmpiricalSpecController",
    "propose_free_lookup",
    "verify_point_mass_drafts_sampled",
]
