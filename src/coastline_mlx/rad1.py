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
import os
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np


# ==============================================================================
# 0. Feature Flags & Constants
# ==============================================================================

SPARSE_TOPK_MAX: int = 256
DEFAULT_RAD1_MAX_INDEX_TOKENS: int = 65536


def rad1_max_index_tokens() -> int:
    """Return max trailing prompt tokens indexed by `StatefulPromptLookup`.

    Controlled by `COASTLINE_RAD1_MAX_INDEX_TOKENS` (default `"65536"`, `<= 0` disables cap).
    Prevents 128K+ prompts from paying excessive Python dict construction in TTFT.
    """
    raw = os.environ.get("COASTLINE_RAD1_MAX_INDEX_TOKENS", str(DEFAULT_RAD1_MAX_INDEX_TOKENS)).strip()
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_RAD1_MAX_INDEX_TOKENS


def rad1_match_gate_enabled() -> bool:
    """Return whether match-length + EWMA/cooldown gating for lookup drafts is enabled.

    Controlled by `COASTLINE_RAD1_MATCH_GATE` (default `"1"`, disable with `"0"` for A/B).
    """
    return os.environ.get("COASTLINE_RAD1_MATCH_GATE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def sparse_sample_enabled() -> bool:
    """Return whether sparse top-k stochastic verification/sampling is enabled.

    Controlled by `COASTLINE_SPARSE_SAMPLE` (default `"1"`, disable with `"0"` for A/B).
    """
    return os.environ.get("COASTLINE_SPARSE_SAMPLE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def rad1_chain_enabled() -> bool:
    """Return whether Neural + N-gram hybrid tail chaining is enabled.

    Controlled by `COASTLINE_RAD1_CHAIN` (default `"1"`, disable with `"0"` for A/B).
    """
    return os.environ.get("COASTLINE_RAD1_CHAIN", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def rad1_margin_cap_enabled() -> bool:
    """Return whether top-2 logit margin acceptance capping is enabled.

    Controlled by `COASTLINE_RAD1_MARGIN_CAP` (default `"1"`, disable with `"0"` for A/B).
    """
    return os.environ.get("COASTLINE_RAD1_MARGIN_CAP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def rad1_multi_hit_enabled() -> bool:
    """Return whether 32-hit multi-occurrence 3-gram indexing with longest backward match is enabled.

    Controlled by `COASTLINE_RAD1_MULTI_HIT` (default `"1"`, disable with `"0"` for A/B).
    """
    return os.environ.get("COASTLINE_RAD1_MULTI_HIT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def can_use_sparse_topk(top_k: int, vocab_size: int) -> bool:
    """Return True when exact sparse top-k sampling/verification should be used."""
    tk = int(top_k)
    return sparse_sample_enabled() and 0 < tk <= SPARSE_TOPK_MAX and int(vocab_size) > 0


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

    MAX_CANDIDATES: int = 32
    MAX_BACKWARD_MATCH: int = 64
    LONG_ENTER_MATCH: int = 12
    SHORT_ENTER_MATCH: int = 6
    TINY_ENTER_MATCH: int = 3
    TINY_CONFIDENCE: float = 0.5
    REALIGN_LOOKBACK: int = 8
    REALIGN_WINDOW: int = 8
    LONG_MISSES_BEFORE_QUIET: int = 4
    LONG_QUIET_ROUNDS: int = 8
    SHORT_MISSES_BEFORE_QUIET: int = 2
    SHORT_QUIET_ROUNDS: int = 16

    def __init__(
        self,
        *,
        min_ngram: int = 2,
        max_ngram: int = 4,
        resume_window: int = 64,
        resume_near: int = 8,
        max_hits_per_ngram: int = 32,
        max_backward_match: int = 64,
        max_index_tokens: Optional[int] = None,
    ) -> None:
        self.min_ngram = max(1, int(min_ngram))
        self.max_ngram = max(self.min_ngram, int(max_ngram))
        self.resume_window = max(0, int(resume_window))
        self.resume_near = max(1, int(resume_near))
        self.max_hits_per_ngram = max(1, int(max_hits_per_ngram))
        self.max_backward_match = max(3, int(max_backward_match))
        self._max_index_tokens: Optional[int] = (
            None if max_index_tokens is None else int(max_index_tokens)
        )

        self._copy: Optional[Tuple[int, int]] = None  # (ctx_len_at_proposal, src_start)
        self._copy_misses: int = 0
        self._indexed_end: int = 0  # exclusive end of already-indexed prefix
        self._indexed_start: int = 0  # first indexed end position (for trailing-window diagnostics)
        self._tables: Dict[int, Dict[Tuple[int, ...], Any]] = {
            g: {} for g in range(self.min_ngram, self.max_ngram + 1)
        }
        # Separate cooldown/miss state for long (>= 12) vs short (< 12) neural-gated matches.
        self._long_misses: int = 0
        self._long_quiet: int = 0
        self._short_misses: int = 0
        self._short_quiet: int = 0
        self._last_proposal_kind: str = ""
        # Match-length + EWMA/cooldown gate state (v0.1.8 greedy/stochastic gating).
        self._gate_cooldown: int = 0
        self._gate_ewma_accept: float = 4.5
        self._gate_attempts: int = 0
        self._last_match_len: int = 0

    @property
    def long_paused(self) -> bool:
        return self._long_quiet > 0

    @property
    def short_paused(self) -> bool:
        return self._short_quiet > 0

    def reset(self) -> None:
        self._copy = None
        self._copy_misses = 0
        self._indexed_end = 0
        self._indexed_start = 0
        self._long_misses = 0
        self._long_quiet = 0
        self._short_misses = 0
        self._short_quiet = 0
        self._last_proposal_kind = ""
        self._gate_cooldown = 0
        self._gate_ewma_accept = 4.5
        self._gate_attempts = 0
        self._last_match_len = 0
        for tbl in self._tables.values():
            tbl.clear()

    def _sync_index(self, context: Sequence[int]) -> None:
        """Index all n-grams ending at positions `end <= len(context) - 1`.

        Stopping at `len(context) - 1` guarantees every indexed occurrence has at
        least one following token in `context` and never self-matches the live tail.
        Caps trailing indexed tokens per sync at `COASTLINE_RAD1_MAX_INDEX_TOKENS`
        (default `65536`) so 128K+ prompts do not stall TTFT on Python dict construction.
        When `COASTLINE_RAD1_MULTI_HIT=1` (default), `g == 3` keeps up to
        `max_hits_per_ngram` (32) newest ending positions per 3-gram for longest
        backward match scoring up to 64 tokens.
        """
        target_end = len(context) - 1
        if target_end <= self._indexed_end:
            return
        multi_hit = rad1_multi_hit_enabled()
        max_idx = (
            self._max_index_tokens
            if self._max_index_tokens is not None
            else rad1_max_index_tokens()
        )
        start_end = max(self._indexed_end + 1, self.min_ngram)
        if max_idx > 0 and (target_end - start_end + 1) > max_idx:
            start_end = max(start_end, target_end - max_idx + 1)
        if self._indexed_end == 0:
            self._indexed_start = start_end
        for end in range(start_end, target_end + 1):
            for g in range(self.min_ngram, self.max_ngram + 1):
                if end >= g:
                    key = tuple(context[end - g : end])
                    tbl = self._tables[g]
                    if g == 3 and multi_hit:
                        hits = tbl.get(key)
                        if hits is None:
                            hits = deque(maxlen=self.max_hits_per_ngram)
                            tbl[key] = hits
                        elif isinstance(hits, int):
                            hits = deque([hits], maxlen=self.max_hits_per_ngram)
                            tbl[key] = hits
                        hits.append(end)
                    else:
                        tbl[key] = end
        self._indexed_end = target_end

    @staticmethod
    def _iter_hits_newest(entry: Any) -> List[int]:
        if entry is None:
            return []
        if isinstance(entry, int):
            return [entry]
        return list(reversed(entry))

    def _best_backward_match(
        self,
        context: Sequence[int],
        *,
        tail_end: Optional[int] = None,
        min_match: int = 3,
        require_next_not: Optional[int] = None,
    ) -> Tuple[Optional[int], int]:
        """Score up to 32 newest 3-gram occurrences by longest backward match (up to 64 tokens).

        Returns `(best_end_exclusive, best_length)` where `context[best_end_exclusive:]`
        follows the matched span, or `(None, 0)` if no occurrence reaches `min_match`.
        """
        ctx_len = len(context)
        t_end = ctx_len if tail_end is None else int(tail_end)
        if t_end < 3 or 3 not in self._tables:
            return None, 0
        key = tuple(context[t_end - 3 : t_end])
        entry = self._tables[3].get(key)
        if entry is None:
            return None, 0

        best_end: Optional[int] = None
        best_len = 0
        examined = 0
        max_b = self.max_backward_match
        max_c = self.max_hits_per_ngram
        for end in self._iter_hits_newest(entry):
            if end >= t_end or end >= ctx_len or end < 3:
                continue
            examined += 1
            if examined > max_c:
                break
            if require_next_not is not None and int(context[end]) == int(require_next_not):
                continue
            length = 3
            cap = min(max_b, end, t_end)
            while length < cap and context[end - 1 - length] == context[t_end - 1 - length]:
                length += 1
            if length > best_len:
                best_end = end
                best_len = length
                if best_len >= max_b:
                    break
        if best_end is None or best_len < int(min_match):
            return None, 0
        return best_end, best_len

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
        if rad1_multi_hit_enabled() and 3 in self._tables and ctx_len > max(3, lo):
            best_end, _ = self._best_backward_match(context, min_match=max(3, lo))
            if best_end is not None and best_end < ctx_len:
                return best_end
        for g in range(self.max_ngram, lo - 1, -1):
            if ctx_len <= g:
                continue
            key = tuple(context[ctx_len - g : ctx_len])
            entry = self._tables[g].get(key)
            for hit in self._iter_hits_newest(entry):
                if hit < ctx_len:
                    return hit
        return None

    def _realigned_proposal(
        self,
        context: Sequence[int],
        limit: int,
        *,
        neural_first_token: int,
        long_enter_match: int,
        minimum_copy: int,
        realign_lookback: int,
        realign_window: int,
    ) -> Tuple[List[int], Optional[int]]:
        """Re-lock onto a copied stretch within `±realign_window` after a short edit break."""
        ctx_len = len(context)
        if limit < minimum_copy or ctx_len <= long_enter_match + 3 or 3 not in self._tables:
            return [], None

        tail = ctx_len - 1
        found: Optional[Tuple[int, int, int]] = None  # (since, hit_end_excl, replaced_tok)
        for since in range(max(0, int(realign_lookback)) + 1):
            prefix_excl = tail - since
            if prefix_excl < long_enter_match + 1:
                break
            replaced = int(context[tail - since])
            hit_end, hit_len = self._best_backward_match(
                context,
                tail_end=prefix_excl,
                min_match=long_enter_match,
                require_next_not=replaced,
            )
            if hit_end is not None and hit_len >= long_enter_match:
                found = (since, hit_end, replaced)
                break

        if found is None:
            return [], None

        since, hit_end_excl, replaced = found
        nominal = hit_end_excl + 1 + since
        win = max(1, int(realign_window))
        low = max(1, nominal - win)
        high = min(ctx_len - minimum_copy, nominal + win, tail - 1)
        if low > high:
            return [], None

        target_tok = int(neural_first_token)
        best_start = -1
        best_key: Optional[Tuple[int, int, int]] = None
        for q in range(low, high + 1):
            if int(context[q]) != target_tok:
                continue
            back = 0
            while back < since and q - 1 - back >= 0 and context[tail - back] == context[q - 1 - back]:
                back += 1
            fits = (q - 1 - since) >= 0 and int(context[q - 1 - since]) == replaced
            cand_key = (-back, 0 if fits else 1, abs(q - nominal))
            if best_key is None or cand_key < best_key:
                best_start = q
                best_key = cand_key

        if best_start < 0:
            return [], None
        end = min(ctx_len, best_start + int(limit))
        if (end - best_start) < minimum_copy:
            return [], None
        return [int(t) for t in context[best_start:end]], best_start

    def propose_with_neural_gate(
        self,
        context: Sequence[int],
        limit: int,
        *,
        neural_first_token: Optional[int] = None,
        neural_prob: Optional[float] = None,
        long_enter_match: int = LONG_ENTER_MATCH,
        short_enter_match: int = SHORT_ENTER_MATCH,
        tiny_enter_match: int = TINY_ENTER_MATCH,
        tiny_confidence: float = TINY_CONFIDENCE,
        minimum_copy: int = 2,
        realign_lookback: int = REALIGN_LOOKBACK,
        realign_window: int = REALIGN_WINDOW,
    ) -> Tuple[List[int], str]:
        """Propose context-copy drafts with neural slot-0 agreement gating for short/realigned matches.

        Returns `(draft_tokens, match_kind)` where `match_kind` is:
          - `"long"`: >= `long_enter_match` (default 12) backward match (no neural agreement needed)
          - `"short"`: `short_enter_match..long_enter_match-1` (default 6..11) confirmed by neural slot-0 agreement
          - `"tiny"`: `tiny_enter_match..short_enter_match-1` (default 3..5) confirmed by neural slot-0 agreement AND `neural_prob >= tiny_confidence` (default 0.5)
          - `"realigned"`: post-edit `±8` realignment after a `>= 12`-token pre-edit match confirmed by neural slot-0 token (`neural_prob >= tiny_confidence` when provided)
          - `""`: no eligible copy proposal.
        """
        ctx_len = len(context)
        lim = int(limit)
        min_c = max(1, int(minimum_copy))
        if lim < min_c or ctx_len < max(3, int(tiny_enter_match)) + 1:
            return [], ""
        self._sync_index(context)

        if self._long_quiet > 0:
            return [], ""

        best_end, best_len = self._best_backward_match(context, min_match=max(3, int(tiny_enter_match)))
        if best_end is not None and best_len >= int(long_enter_match):
            end = min(best_end + lim, ctx_len)
            if (end - best_end) >= min_c:
                self._copy = (ctx_len, best_end)
                self._copy_misses = 0
                self._last_proposal_kind = "long"
                return [int(t) for t in context[best_end:end]], "long"

        # Short (6..11) and tiny (3..5) matches are gated by independent `_short_quiet`
        # so noisy short matches never cool down long copies.
        if self._short_quiet == 0 and best_end is not None:
            end = min(best_end + lim, ctx_len)
            if (end - best_end) >= min_c:
                first_tok = int(context[best_end])
                if best_len >= int(short_enter_match):
                    if neural_first_token is None or int(neural_first_token) == first_tok:
                        self._copy = (ctx_len, best_end)
                        self._copy_misses = 0
                        self._last_proposal_kind = "short"
                        return [int(t) for t in context[best_end:end]], "short"
                elif best_len >= int(tiny_enter_match):
                    if (
                        neural_first_token is not None
                        and int(neural_first_token) == first_tok
                        and neural_prob is not None
                        and math.isfinite(float(neural_prob))
                        and float(neural_prob) >= float(tiny_confidence)
                    ):
                        self._copy = (ctx_len, best_end)
                        self._copy_misses = 0
                        self._last_proposal_kind = "tiny"
                        return [int(t) for t in context[best_end:end]], "tiny"

        # Post-edit ±8 realignment confirmed by neural slot-0 token.
        if neural_first_token is not None and (
            neural_prob is None
            or (math.isfinite(float(neural_prob)) and float(neural_prob) >= float(tiny_confidence))
        ):
            realigned, r_start = self._realigned_proposal(
                context,
                lim,
                neural_first_token=int(neural_first_token),
                long_enter_match=int(long_enter_match),
                minimum_copy=min_c,
                realign_lookback=int(realign_lookback),
                realign_window=int(realign_window),
            )
            if realigned and r_start is not None:
                self._copy = (ctx_len, r_start)
                self._copy_misses = 0
                self._last_proposal_kind = "realigned"
                return realigned, "realigned"

        return [], ""

    def observe_gated_outcome(self, accepted: int, match_kind: Optional[str] = None) -> None:
        """Record verification outcome for a neural-gated copy with separate long vs short cooldowns.

        `"tiny"` and `"realigned"` matches never cool down either source; `"short"` misses only
        affect `_short_quiet` and never pause long copies.
        """
        kind = self._last_proposal_kind if match_kind is None else str(match_kind)
        acc = int(accepted)
        if kind in ("tiny", "realigned", ""):
            return
        if kind == "short":
            if acc > 0:
                self._short_misses = 0
                return
            self._short_misses += 1
            if self._short_misses >= self.SHORT_MISSES_BEFORE_QUIET:
                self._short_misses = 0
                self._short_quiet = self.SHORT_QUIET_ROUNDS
            return
        if kind == "long":
            if acc > 0:
                self._long_misses = 0
                return
            self._long_misses += 1
            if self._long_misses >= self.LONG_MISSES_BEFORE_QUIET:
                self._long_misses = 0
                self._long_quiet = self.LONG_QUIET_ROUNDS

    def note_gated_round_without_copy(self) -> None:
        """Advance quiet cooldown counters by one non-copy round."""
        if self._long_quiet > 0:
            self._long_quiet -= 1
        elif self._short_quiet > 0:
            self._short_quiet -= 1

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

    def propose_with_match_len_gate(
        self,
        context: Sequence[int],
        limit: int,
        *,
        stochastic: bool = False,
        min_match_greedy: int = 6,
        min_match_stochastic: int = 8,
        min_avail: int = 4,
    ) -> Tuple[List[int], bool]:
        """Propose context-copy drafts gated by backward match length, EWMA accept, and cooldown.

        Reuses `_best_backward_match` to enforce strong suffix matches:
          - Greedy (`stochastic=False`): requires `>= min_match_greedy` (default `6`),
            tightening to `>= 8` when `attempts >= 2` and `ewma_accept < 4.5`.
          - Stochastic (`stochastic=True`): requires `>= min_match_stochastic` (default `8`),
            tightening to `>= 10` when `attempts >= 2` and `ewma_accept < 5.0`.
        Gated dynamically by `COASTLINE_RAD1_MATCH_GATE` (default `"1"`). When disabled,
        falls back to `propose(..., fresh_min_ngram=4)`.
        """
        lim = int(limit)
        ctx_len = len(context)
        if lim <= 0 or ctx_len < 4:
            self._last_match_len = 0
            return [], False
        if not rad1_match_gate_enabled():
            return self.propose(context, lim, fresh_min_ngram=4)

        self._sync_index(context)
        if self._gate_cooldown > 0:
            self._gate_cooldown -= 1
            self._last_match_len = 0
            return [], False

        if stochastic:
            base_req = max(3, int(min_match_stochastic))
            tight_req = max(base_req + 2, 10)
            min_req = (
                tight_req
                if (self._gate_attempts >= 2 and self._gate_ewma_accept < 5.0)
                else base_req
            )
        else:
            base_req = max(3, int(min_match_greedy))
            tight_req = max(base_req + 2, 8)
            min_req = (
                tight_req
                if (self._gate_attempts >= 2 and self._gate_ewma_accept < 4.5)
                else base_req
            )

        best_end, best_len = self._best_backward_match(context, min_match=min_req)
        if best_end is None or best_len < min_req or best_end >= ctx_len:
            self._last_match_len = 0
            return [], False

        avail = ctx_len - best_end
        req_avail = min(lim, max(1, int(min_avail)))
        if avail < req_avail:
            self._last_match_len = 0
            return [], False

        follow_start = self._follow(context)
        continuing = follow_start is not None and follow_start == best_end
        self._copy = (ctx_len, best_end)
        self._copy_misses = 0
        self._last_match_len = int(best_len)
        end = min(best_end + lim, ctx_len)
        return [int(t) for t in context[best_end:end]], continuing

    def observe_match_gate_outcome(self, accepted: int, *, stochastic: bool = False) -> None:
        """Update EWMA acceptance and apply cooldown (`2` greedy / `4` stochastic) on weak accepts."""
        acc = max(0, int(accepted))
        self._gate_attempts += 1
        self._gate_ewma_accept = 0.7 * self._gate_ewma_accept + 0.3 * float(acc)
        if stochastic:
            if acc < 3:
                self._gate_cooldown = 4
        else:
            if acc < 2:
                self._gate_cooldown = 2

    def peek_continuation(
        self,
        context: Sequence[int],
        max_len: int,
        *,
        min_match: int = 3,
    ) -> Optional[Tuple[int, List[int]]]:
        """Read-only peek of the best suffix continuation (`match_len >= min_match`).

        Designed for merging SAM/prompt-lookup continuations into the unified adaptive
        speculative tree alongside `DFlash2` (and linear tail-chaining) WITHOUT mutating
        cooldown, attempts, EWMA, copy cursor, or match-gate state.

        Returns `(match_len, continuation_tokens)` or `None` if no match reaches `min_match`.
        """
        lim = int(max_len)
        eff_min = max(1, int(min_match))
        ctx_len = len(context)
        if lim <= 0 or ctx_len <= eff_min:
            return None

        self._sync_index(context)

        best_end: Optional[int] = None
        best_len = 0
        if eff_min >= 3 and 3 in self._tables:
            best_end, best_len = self._best_backward_match(context, min_match=eff_min)
        else:
            max_b = self.max_backward_match
            max_c = self.max_hits_per_ngram
            lo_g = max(self.min_ngram, eff_min)
            for g in range(self.max_ngram, lo_g - 1, -1):
                if ctx_len <= g or g not in self._tables:
                    continue
                key = tuple(context[ctx_len - g : ctx_len])
                entry = self._tables[g].get(key)
                if entry is None:
                    continue
                examined = 0
                for end in self._iter_hits_newest(entry):
                    if end >= ctx_len or end < g:
                        continue
                    examined += 1
                    if examined > max_c:
                        break
                    length = g
                    cap = min(max_b, end, ctx_len)
                    while (
                        length < cap
                        and context[end - 1 - length] == context[ctx_len - 1 - length]
                    ):
                        length += 1
                    if length > best_len:
                        best_end = end
                        best_len = length
                        if best_len >= max_b:
                            break
                if best_end is not None and best_len >= eff_min:
                    break

        if best_end is None or best_len < eff_min or best_end >= ctx_len:
            return None
        end = min(best_end + lim, ctx_len)
        cont = [int(t) for t in context[best_end:end]]
        if not cont:
            return None
        return int(best_len), cont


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

    def propose(
        self,
        suffix_tokens: Sequence[int],
        limit: int,
        *,
        min_ngram: Optional[int] = None,
    ) -> List[int]:
        """Look up up to `limit` tokens following the longest matching suffix."""
        lo_g = self.min_ngram if min_ngram is None else max(self.min_ngram, int(min_ngram))
        if limit <= 0 or len(suffix_tokens) < lo_g:
            return []
        with self._lock:
            if not self._buf:
                return []
            buf = self._buf
            base = self._base_offset
            buf_len = len(buf)
            s_len = len(suffix_tokens)
            for g in range(self.max_ngram, lo_g - 1, -1):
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

    def expected_emit(
        self,
        k: int,
        *,
        regime: Optional[int] = None,
        last_top2_margin: Optional[float] = None,
    ) -> float:
        """Expected total tokens emitted (`accepted + 1`) for a draft of length `k`.

        When `last_top2_margin` is finite and `>= 0` (and `COASTLINE_RAD1_MARGIN_CAP=1`),
        caps slot-0 predicted acceptance by `sigmoid(margin / 2.0)` and slot-1 by
        `sigmoid(margin / 3.0)` (matching `CBv2MTPMarginalDepthPolicy`).
        """
        if k <= 0:
            return 1.0
        reg = (1 if self.last_full_accept else 0) if regime is None else int(regime)
        arr = self.probs[reg]
        cap_margin: Optional[float] = None
        if (
            last_top2_margin is not None
            and rad1_margin_cap_enabled()
            and math.isfinite(float(last_top2_margin))
            and float(last_top2_margin) >= 0.0
        ):
            cap_margin = float(last_top2_margin)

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
            if cap_margin is not None:
                if d == 0:
                    p_d = min(p_d, _sigmoid(cap_margin / 2.0))
                elif d == 1:
                    p_d = min(p_d, _sigmoid(cap_margin / 3.0))
            p_d = min(max(p_d, 0.02), 0.99)
            joint *= p_d
            total += joint
        return total

    def relax_toward_prior(self, steps: int = 1, rate: float = 1.0 / 64.0) -> None:
        """Relax acceptance estimates toward `self.prior` during plain-step pauses."""
        n_steps = int(steps)
        if n_steps <= 0:
            return
        keep = (1.0 - float(rate)) ** n_steps
        for arr in self.probs:
            for d in range(len(arr)):
                arr[d] = self.prior + (arr[d] - self.prior) * keep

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
    COLD_OUTLIER_FACTOR: float = 1.5
    SNAP_DOWN_FRACTION: float = 0.5
    PRIOR_RELAX_RATE: float = 1.0 / 64.0

    def __init__(
        self,
        *,
        prior_width_ratios: Optional[Dict[int, float]] = None,
        prior_slope: float = 0.35,
        prior_neural_draft_ratio: float = 0.15,
        prior_neural_draft_fixed_ratio: Optional[float] = None,
        prior_neural_draft_marginal_ratio: Optional[float] = None,
        prior_rollback_ratio: float = 0.0,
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
        if prior_neural_draft_fixed_ratio is None and prior_neural_draft_marginal_ratio is None:
            if self._neural_draft_scales_with_k:
                self._prior_neural_draft_fixed_ratio = 0.0
                self._prior_neural_draft_marginal_ratio = max(0.0, float(prior_neural_draft_ratio))
            else:
                self._prior_neural_draft_fixed_ratio = max(0.0, float(prior_neural_draft_ratio))
                self._prior_neural_draft_marginal_ratio = 0.0
        else:
            self._prior_neural_draft_fixed_ratio = max(0.0, float(prior_neural_draft_fixed_ratio or 0.0))
            self._prior_neural_draft_marginal_ratio = max(0.0, float(prior_neural_draft_marginal_ratio or 0.0))
        self._prior_rollback_ratio = max(0.0, float(prior_rollback_ratio))
        self._max_pause_steps = max(0, int(max_pause_steps))
        self._min_gain_margin = float(min_gain_margin)

        self._plain_sec: Optional[float] = None
        self._ratios: Dict[int, Tuple[float, int]] = {}  # width -> (ratio, last_step)
        self._seen_widths: set[int] = set()
        self._neural_draft_sec: Optional[float] = None
        self._neural_draft_fixed_sec: Optional[float] = None
        self._neural_draft_marginal_sec: Optional[float] = None
        self._neural_draft_by_k: Dict[int, float] = {}
        self._rollback_sec: Optional[float] = None
        self._discarded_draft_sec_ema: Optional[float] = None
        self._discard_rate_ema: float = 0.0
        self._steps: int = 0

        self.reach: Dict[str, SourceReach] = {
            "neural": SourceReach(rate=0.25, prior=float(neural_prior_accept)),
            "lookup": SourceReach(rate=0.45, prior=float(lookup_prior_accept)),
        }

        self._pause_remaining: int = 0
        self._pause_backoff: int = 1
        self._reprobe_due: bool = False
        self._shadow_drafts: Dict[str, Tuple[int, List[int]]] = {}  # source -> (ctx_len, tokens)
        self._last_top2_margin: Optional[float] = None

        # Diagnostics
        self.lookup_rounds: int = 0
        self.neural_rounds: int = 0
        self.pause_plain_steps: int = 0
        self.lookup_accepted: int = 0
        self.lookup_drafted: int = 0
        self.discarded_draft_rounds: int = 0
        self.discarded_draft_sec: float = 0.0
        self.total_rollback_sec: float = 0.0

    def _ema(self, cur: Optional[float], sample: float) -> float:
        if cur is None:
            return sample
        alpha = self.RISE if sample > cur else self.FALL
        return cur + alpha * (sample - cur)

    def _observe_neural_draft_cost(self, k: int, draft_sec: float) -> None:
        """Update fixed + marginal neural draft latency model `D(k) = D_fixed + k * D_marginal`."""
        sec = float(draft_sec)
        if sec <= 0.0:
            return
        k_i = max(1, int(k))
        per_unit = (sec / float(k_i)) if self._neural_draft_scales_with_k else sec
        self._neural_draft_sec = self._ema(self._neural_draft_sec, per_unit)
        self._neural_draft_by_k[k_i] = self._ema(self._neural_draft_by_k.get(k_i), sec)

        if len(self._neural_draft_by_k) >= 2:
            ks = list(self._neural_draft_by_k.keys())
            ts = [self._neural_draft_by_k[kj] for kj in ks]
            n = float(len(ks))
            mean_k = sum(ks) / n
            mean_t = sum(ts) / n
            var_k = sum((float(kj) - mean_k) ** 2 for kj in ks)
            if var_k > 1e-9:
                cov_kt = sum((float(kj) - mean_k) * (tj - mean_t) for kj, tj in zip(ks, ts))
                slope = max(0.0, cov_kt / var_k)
                intercept = max(0.0, mean_t - slope * mean_k)
                if intercept == 0.0 and mean_k > 0.0:
                    slope = max(0.0, mean_t / mean_k)
                self._neural_draft_fixed_sec = self._ema(self._neural_draft_fixed_sec, intercept)
                self._neural_draft_marginal_sec = self._ema(self._neural_draft_marginal_sec, slope)
                return

        # Single distinct `k` observed so far: partition according to configured prior fixed/marginal split.
        p_fix = self._prior_neural_draft_fixed_ratio
        p_marg = self._prior_neural_draft_marginal_ratio
        p_tot = p_fix + float(k_i) * p_marg
        if p_tot > 1e-9:
            fixed_est = sec * (p_fix / p_tot)
            marg_est = sec * (p_marg / p_tot)
        else:
            fixed_est = 0.0 if self._neural_draft_scales_with_k else sec
            marg_est = (sec / float(k_i)) if self._neural_draft_scales_with_k else 0.0
        self._neural_draft_fixed_sec = self._ema(self._neural_draft_fixed_sec, fixed_est)
        self._neural_draft_marginal_sec = self._ema(self._neural_draft_marginal_sec, marg_est)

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

    def neural_draft_cost_ratio(self, k: Optional[int] = None) -> float:
        """Expected neural draft cost in units of a `B = 1` step.

        When `k` is provided, evaluates `D(k) / T_plain = (D_fixed + k * D_marginal) / T_plain`
        plus amortized discarded-draft overhead. When `k is None`, returns the legacy scalar ratio.
        """
        if k is None:
            if self._neural_draft_sec is not None and self._plain_sec is not None and self._plain_sec > 1e-6:
                return max(0.0, self._neural_draft_sec / self._plain_sec)
            return self._prior_neural_draft_ratio

        kf = float(max(0, int(k)))
        if (
            self._neural_draft_fixed_sec is not None
            and self._neural_draft_marginal_sec is not None
            and self._plain_sec is not None
            and self._plain_sec > 1e-6
        ):
            base_r = max(
                0.0,
                (self._neural_draft_fixed_sec + kf * self._neural_draft_marginal_sec) / self._plain_sec,
            )
        else:
            base_r = max(
                0.0,
                self._prior_neural_draft_fixed_ratio + kf * self._prior_neural_draft_marginal_ratio,
            )

        if self._discard_rate_ema > 1e-6:
            if (
                self._discarded_draft_sec_ema is not None
                and self._plain_sec is not None
                and self._plain_sec > 1e-6
            ):
                disc_r = max(0.0, self._discarded_draft_sec_ema / self._plain_sec)
            else:
                disc_r = base_r
            base_r += (self._discard_rate_ema / max(1.0 - self._discard_rate_ema, 0.20)) * disc_r
        return base_r

    def rollback_cost_ratio(self) -> float:
        """Expected verify rollback/replay latency in units of a `B = 1` step."""
        if self._rollback_sec is not None and self._plain_sec is not None and self._plain_sec > 1e-6:
            return max(0.0, self._rollback_sec / self._plain_sec)
        return self._prior_rollback_ratio

    def set_last_top2_margin(self, margin: Optional[float]) -> None:
        """Store the latest finite non-negative target top-2 logit margin (`top1 - top2`)."""
        if margin is None:
            self._last_top2_margin = None
            return
        m = float(margin)
        if math.isfinite(m) and m >= 0.0:
            self._last_top2_margin = m

    def is_cold_outlier(self, width: int, sample_ratio: Optional[float] = None) -> bool:
        """Return True when `sample_ratio` (or stored ratio for `width`) violates warm monotonic/sublinear bounds."""
        w = max(1, int(width))
        if w <= 1:
            return False
        if sample_ratio is None:
            entry = self._ratios.get(w)
            if entry is None:
                return False
            r = float(entry[0])
        else:
            r = float(sample_ratio)
        if not math.isfinite(r) or r <= 0.0:
            return True
        factor = self.COLD_OUTLIER_FACTOR
        if r >= factor * float(w):
            return True
        for other_w, (other_r, _) in self._ratios.items():
            if other_w == w or other_r <= 0.0:
                continue
            if other_w < w and (r * float(other_w)) >= (factor * float(w) * other_r):
                return True
            if other_w > w and r >= (factor * other_r):
                return True
        return False

    def record_plain_step(
        self,
        step_sec: float,
        *,
        last_top2_margin: Optional[float] = None,
    ) -> None:
        if last_top2_margin is not None:
            self.set_last_top2_margin(last_top2_margin)
        # Slowly relax stalled acceptance estimates toward prior during plain-step pauses.
        for src in self.reach.values():
            src.relax_toward_prior(steps=1, rate=self.PRIOR_RELAX_RATE)
        if step_sec <= 0.0:
            return
        if 1 not in self._seen_widths:
            self._seen_widths.add(1)
            if self._plain_sec is None:
                self._plain_sec = step_sec
            return
        if self._plain_sec is not None and step_sec < self.SNAP_DOWN_FRACTION * self._plain_sec:
            self._plain_sec = step_sec
        else:
            self._plain_sec = self._ema(self._plain_sec, step_sec)
        self._steps += 1

    def record_discarded_draft(
        self,
        draft_sec: float,
        *,
        source: str = "neural",
        drafted: int = 1,
    ) -> None:
        """Account for a draft round that ran and was discarded (e.g. low confidence) before verify."""
        sec = max(0.0, float(draft_sec))
        self.discarded_draft_rounds += 1
        self.discarded_draft_sec += sec
        if source == "neural":
            if sec > 0.0:
                self._discarded_draft_sec_ema = self._ema(self._discarded_draft_sec_ema, sec)
                self._observe_neural_draft_cost(max(1, int(drafted)), sec)
            self._discard_rate_ema += 0.25 * (1.0 - self._discard_rate_ema)
        self._steps += 1

    def record_rollback(self, rollback_sec: float) -> None:
        """Account for verify KV/conv rollback or draft-tap replay overhead."""
        sec = float(rollback_sec)
        if sec <= 0.0:
            return
        self.total_rollback_sec += sec
        self._rollback_sec = self._ema(self._rollback_sec, sec)

    def record_verify_step(
        self,
        *,
        width: int,
        verify_sec: float,
        source: str,
        drafted: int,
        accepted: int,
        draft_sec: float = 0.0,
        draft_k: Optional[int] = None,
        rollback_sec: float = 0.0,
        last_top2_margin: Optional[float] = None,
    ) -> None:
        """Record measured latency and acceptance for one speculative verify cycle."""
        if last_top2_margin is not None:
            self.set_last_top2_margin(last_top2_margin)
        w = max(1, int(width))
        if verify_sec > 0.0:
            if w not in self._seen_widths:
                self._seen_widths.add(w)
            elif w == 1:
                if (
                    self._plain_sec is not None
                    and verify_sec < self.SNAP_DOWN_FRACTION * self._plain_sec
                ):
                    self._plain_sec = verify_sec
                else:
                    self._plain_sec = self._ema(self._plain_sec, verify_sec)
            elif self._plain_sec is None:
                # Anchor plain_sec from the first WARM measurement (not cold 1st step!)
                # so steady-state width `w` never gets an artificially low ratio.
                est_ratio = self._prior_ratios.get(w, 1.0 + self._prior_slope * (w - 1))
                self._plain_sec = verify_sec / max(est_ratio, 1.0)
            elif self._plain_sec > 1e-6:
                sample_ratio = verify_sec / self._plain_sec
                cur_r = self._ratios[w][0] if w in self._ratios else None
                if cur_r is not None and sample_ratio < self.SNAP_DOWN_FRACTION * cur_r:
                    # Immediate snap-down when a stale/cold estimate drops by > 2x.
                    self._ratios[w] = (max(1.0, sample_ratio), self._steps)
                elif (
                    cur_r is not None and sample_ratio > self.COLD_OUTLIER_FACTOR * cur_r
                ) or self.is_cold_outlier(w, sample_ratio):
                    # Reject cold compile / OS stall spikes violating warm ratio bounds.
                    pass
                else:
                    new_r = self._ema(cur_r, sample_ratio)
                    self._ratios[w] = (max(1.0, new_r), self._steps)

        if source == "neural":
            if draft_sec > 0.0:
                eff_draft_k = max(1, int(draft_k if draft_k is not None else drafted))
                self._observe_neural_draft_cost(eff_draft_k, draft_sec)
            self._discard_rate_ema += 0.25 * (0.0 - self._discard_rate_ema)

        if rollback_sec > 0.0:
            self.record_rollback(rollback_sec)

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
            self._reprobe_due = False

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

    def record_step(
        self,
        *,
        width: int,
        step_sec: float,
        source: str = "neural",
        drafted: int = 0,
        accepted: int = 0,
        draft_sec: float = 0.0,
        draft_k: Optional[int] = None,
        rollback_sec: float = 0.0,
        last_top2_margin: Optional[float] = None,
    ) -> None:
        """Unified step recorder delegating to `record_plain_step` (`width <= 1`) or `record_verify_step`."""
        if int(width) <= 1 and int(drafted) <= 0:
            self.record_plain_step(step_sec, last_top2_margin=last_top2_margin)
            return
        self.record_verify_step(
            width=width,
            verify_sec=step_sec,
            source=source,
            drafted=drafted,
            accepted=accepted,
            draft_sec=draft_sec,
            draft_k=draft_k,
            rollback_sec=rollback_sec,
            last_top2_margin=last_top2_margin,
        )

    def expected_throughput_gain(
        self,
        source: str,
        k: int,
        *,
        regime: Optional[int] = None,
        last_top2_margin: Optional[float] = None,
    ) -> float:
        """Expected tokens/sec multiplier vs plain `B = 1` for verifying `k` tokens.

        Computes `E[emitted(k)] / ((T_verify(k + 1) + D(k) + T_rollback) / T_plain)`.
        """
        if k <= 0:
            return 1.0
        src = self.reach[source]
        eff_margin = (
            last_top2_margin
            if last_top2_margin is not None
            else (self._last_top2_margin if source == "neural" else None)
        )
        e_emit = src.expected_emit(k, regime=regime, last_top2_margin=eff_margin)
        draft_r = self.neural_draft_cost_ratio(k) if source == "neural" else 0.0
        total_cost = self.width_cost_ratio(k + 1) + draft_r + self.rollback_cost_ratio()
        return e_emit / max(total_cost, 1e-6)

    def choose_optimal_k(
        self,
        source: str,
        max_k: int,
        *,
        min_k: int = 1,
        regime: Optional[int] = None,
        allow_pause: bool = True,
        last_top2_margin: Optional[float] = None,
    ) -> Tuple[int, float]:
        """Select optimal draft length `k* in {0} U [min_k..max_k]` maximizing expected TPS."""
        if last_top2_margin is not None:
            self.set_last_top2_margin(last_top2_margin)
        hi = max(0, int(max_k))
        if hi == 0:
            return 0, 1.0

        best_k = 0
        best_gain = self._min_gain_margin if allow_pause else 0.0
        lo = max(1, int(min_k))
        for k in range(lo, hi + 1):
            gain = self.expected_throughput_gain(
                source, k, regime=regime, last_top2_margin=last_top2_margin
            )
            if gain > best_gain:
                best_gain = gain
                best_k = k

        if best_k == 0 and allow_pause:
            return 0, 1.0
        return best_k, best_gain

    def choose_plan(
        self,
        source: str,
        max_k: int,
        *,
        min_k: int = 1,
        regime: Optional[int] = None,
        allow_pause: bool = True,
        last_top2_margin: Optional[float] = None,
    ) -> Tuple[int, float]:
        """Alias for `choose_optimal_k(..., last_top2_margin=...)`."""
        return self.choose_optimal_k(
            source,
            max_k,
            min_k=min_k,
            regime=regime,
            allow_pause=allow_pause,
            last_top2_margin=last_top2_margin,
        )

    def should_pause_neural(self) -> bool:
        """Check whether neural drafting is currently in an exponential backoff pause."""
        if self._pause_remaining > 0:
            self._pause_remaining -= 1
            self.pause_plain_steps += 1
            if self._pause_remaining == 0:
                self._reprobe_due = True
            return True
        return False

    def consume_reprobe(self) -> bool:
        """Return True once right after a neural backoff pause expires to allow a re-probe."""
        if self._reprobe_due:
            self._reprobe_due = False
            self._discard_rate_ema *= 0.5
            return True
        return False

    def trigger_neural_pause(self) -> None:
        """Pause neural drafting for `backoff` plain steps after unprofitable rounds."""
        if self._max_pause_steps <= 0:
            return
        self._pause_remaining = min(self._pause_backoff, self._max_pause_steps)
        self._pause_backoff = min(self._pause_backoff * 2, self._max_pause_steps)
        self._reprobe_due = False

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
            "draft_fixed_ms": (
                round(self._neural_draft_fixed_sec * 1e3, 2)
                if self._neural_draft_fixed_sec is not None
                else None
            ),
            "draft_marginal_ms": (
                round(self._neural_draft_marginal_sec * 1e3, 2)
                if self._neural_draft_marginal_sec is not None
                else None
            ),
            "rollback_ms": round(self._rollback_sec * 1e3, 3) if self._rollback_sec else None,
            "width_ratios": {str(w): round(r, 3) for w, (r, _) in sorted(self._ratios.items())},
            "lookup_rounds": self.lookup_rounds,
            "neural_rounds": self.neural_rounds,
            "pause_plain_steps": self.pause_plain_steps,
            "discarded_draft_rounds": self.discarded_draft_rounds,
            "discarded_draft_sec": round(self.discarded_draft_sec, 4),
            "lookup_drafted": self.lookup_drafted,
            "lookup_accepted": self.lookup_accepted,
            "last_top2_margin": (
                round(self._last_top2_margin, 3) if self._last_top2_margin is not None else None
            ),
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
    use_match_gate: bool = False,
    stochastic: bool = False,
    min_match_greedy: int = 6,
    min_match_stochastic: int = 8,
) -> Tuple[List[int], bool]:
    """Query `StatefulPromptLookup` first, then `CrossRequestSessionIndex` if empty.

    When `use_match_gate=True` and `COASTLINE_RAD1_MATCH_GATE=1`, enforces backward
    match-length + EWMA/cooldown gating (`propose_with_match_len_gate`) to avoid
    low-acceptance false positives under greedy/stochastic DFlash2 decoding.

    Returns `(draft_tokens, is_continuing_copy)`.
    """
    if use_match_gate and rad1_match_gate_enabled():
        was_cooling = prompt_lookup._gate_cooldown > 0
        draft, continuing = prompt_lookup.propose_with_match_len_gate(
            context,
            limit,
            stochastic=stochastic,
            min_match_greedy=min_match_greedy,
            min_match_stochastic=min_match_stochastic,
        )
        if draft:
            return draft, continuing
        if (
            not was_cooling
            and not stochastic
            and session_index is not None
            and session_index.max_ngram >= int(min_match_greedy)
            and len(context) >= int(min_match_greedy)
        ):
            s_draft = session_index.propose(
                context[-session_index.max_ngram :],
                limit,
                min_ngram=int(min_match_greedy),
            )
            if s_draft:
                return s_draft, False
        return [], False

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


def propose_chain_suffix(
    context_tokens: Sequence[int],
    neural_drafts: Sequence[int],
    *,
    prompt_lookup: Optional[StatefulPromptLookup] = None,
    session_index: Optional[CrossRequestSessionIndex] = None,
    max_extra: int,
    min_ngram: int = 3,
) -> Tuple[List[int], str]:
    """Extend a short neural draft with a high-precision free N-gram tail without mutating lookup state.

    Forms a small virtual tail `context_tokens[-max_ngram:] + neural_drafts` and performs a
    strictly read-only lookup (`max_ngram -> min_ngram`, default `4 -> 3`) against
    `prompt_lookup._tables` first and then `session_index` (if available).

    Returns `(extra_tokens, source_label)` where `source_label` is `"prompt"`, `"session"`,
    or `""` if no high-confidence continuation exists.
    """
    extra_cap = int(max_extra)
    if extra_cap <= 0 or not neural_drafts:
        return [], ""

    eff_min_g = max(1, int(min_ngram))
    ctx_len = len(context_tokens)

    # 1. Read-only lookup in `prompt_lookup._tables` (never mutates `_tables`, `_indexed_end`, or `_copy`)
    if prompt_lookup is not None and ctx_len > 0:
        max_g = int(prompt_lookup.max_ngram)
        lo_g = max(eff_min_g, int(prompt_lookup.min_ngram))
        if max_g >= lo_g:
            prefix = context_tokens[-max_g:] if ctx_len >= max_g else context_tokens
            virtual_tail = [int(t) for t in prefix] + [int(t) for t in neural_drafts]
            v_len = len(virtual_tail)
            for g in range(max_g, lo_g - 1, -1):
                if v_len < g:
                    continue
                tbl = prompt_lookup._tables.get(g)
                if not tbl:
                    continue
                key = tuple(virtual_tail[v_len - g : v_len])
                entry = tbl.get(key)
                if entry is not None:
                    hit: Optional[int] = None
                    if isinstance(entry, int):
                        if 0 <= entry < ctx_len:
                            hit = entry
                    else:
                        for cand in reversed(entry):
                            if 0 <= cand < ctx_len:
                                hit = int(cand)
                                break
                    if hit is not None:
                        end = min(hit + extra_cap, ctx_len)
                        extra = [int(t) for t in context_tokens[hit:end]]
                        if extra:
                            return extra, "prompt"

    # 2. Fall back to cross-request rolling session index (thread-safe read-only query)
    if session_index is not None:
        s_max_g = int(session_index.max_ngram)
        s_lo_g = max(eff_min_g, int(session_index.min_ngram))
        if s_max_g >= s_lo_g:
            s_prefix = context_tokens[-s_max_g:] if ctx_len >= s_max_g else context_tokens
            s_tail = [int(t) for t in s_prefix] + [int(t) for t in neural_drafts]
            if len(s_tail) >= s_lo_g:
                s_extra = session_index.propose(
                    s_tail[-s_max_g:],
                    extra_cap,
                    min_ngram=s_lo_g,
                )
                if s_extra:
                    return s_extra, "session"

    return [], ""


# ==============================================================================
# 5. Exact Sparse Top-K Stochastic Sampling & Verification (Lossless `temp > 0`)
# ==============================================================================


def _draw_uniform(rng: Optional[Any]) -> float:
    if rng is None:
        return float(random.random())
    if hasattr(rng, "random"):
        return float(rng.random())
    if callable(rng):
        return float(rng())
    raise TypeError(f"Unsupported rng object: {type(rng)!r}")


def extract_sparse_topk_rows(
    logits_2d: mx.array,
    *,
    temp: float,
    top_k: int,
) -> Tuple[mx.array, mx.array]:
    """Extract exact top-k `(indices, probs)` per row using ONE GPU `mx.argpartition`.

    Eliminates full-vocab `mx.argsort` and full-vocab `mx.softmax`: selects the top-`k`
    entries per row, gathers only `k` scaled logits, and runs exact FP32 `mx.softmax`
    over just those `k` values -> `(tk_idx [R, k], tk_probs [R, k])`.
    """
    if logits_2d.ndim != 2:
        raise ValueError(
            f"extract_sparse_topk_rows expects 2D [R, V] logits, got shape {tuple(logits_2d.shape)}"
        )
    r, vocab = int(logits_2d.shape[0]), int(logits_2d.shape[1])
    k = max(1, min(int(top_k), vocab))
    scaled = logits_2d.astype(mx.float32) / float(temp)
    scaled = mx.where(
        mx.isfinite(scaled),
        scaled,
        mx.array(-float("inf"), dtype=mx.float32),
    )
    if k < vocab:
        tk_idx = mx.argpartition(-scaled, kth=k - 1, axis=-1)[:, :k].astype(mx.int32)
        tk_vals = mx.take_along_axis(scaled, tk_idx, axis=-1)
    else:
        tk_idx = mx.broadcast_to(mx.arange(vocab, dtype=mx.int32)[None, :], (r, vocab))
        tk_vals = scaled
    tk_probs = mx.softmax(tk_vals, axis=-1)
    return tk_idx, tk_probs


def sparse_dist_from_topk_row(
    idx_row: Sequence[int],
    prob_row: Sequence[float],
    *,
    top_p: float = 1.0,
) -> Tuple[List[int], List[float]]:
    """Sort a top-k `(idx, prob)` row descending, apply exact `top_p` nucleus cutoff, and renormalize.

    Matches full-vocab `top_p` semantics: keeps the smallest descending prefix whose
    cumulative probability is `>= top_p` (always at least 1 token), then renormalizes in FP64.
    """
    pairs = sorted(
        (
            (int(tid), float(p))
            for tid, p in zip(idx_row, prob_row)
            if math.isfinite(float(p)) and float(p) > 0.0
        ),
        key=lambda item: (-item[1], item[0]),
    )
    if not pairs:
        fallback_id = int(idx_row[0]) if len(idx_row) > 0 else 0
        return [fallback_id], [1.0]

    total = sum(p for _, p in pairs)
    if total <= 0.0:
        return [pairs[0][0]], [1.0]
    if abs(total - 1.0) > 1e-9:
        pairs = [(tid, p / total) for tid, p in pairs]

    tp = float(top_p)
    if 0.0 < tp < 1.0:
        cum = 0.0
        keep = len(pairs)
        for i, (_, p) in enumerate(pairs):
            cum += p
            if cum >= tp:
                keep = i + 1
                break
        pairs = pairs[: max(1, keep)]
        norm = sum(p for _, p in pairs)
        if norm > 0.0:
            pairs = [(tid, p / norm) for tid, p in pairs]

    return [tid for tid, _ in pairs], [p for _, p in pairs]


def sample_sparse_dist(
    ids: Sequence[int],
    probs: Sequence[float],
    rng: Optional[Any] = None,
) -> int:
    """Sample one token ID from a sparse `(ids, probs)` distribution."""
    if not ids:
        return 0
    # Sort by ascending token ID so CDF order matches dense full-vocab `np.cumsum`
    # (seed-aligned coupling for identical uniform draws; O(k log k) for k <= 256).
    ordered = sorted(zip(ids, probs), key=lambda item: int(item[0]))
    total = sum(max(0.0, float(p)) for _, p in ordered)
    if total <= 0.0:
        return int(ordered[0][0])
    u = _draw_uniform(rng) * total
    acc = 0.0
    for tid, p in ordered:
        pw = max(0.0, float(p))
        acc += pw
        if acc > u:
            return int(tid)
    return int(ordered[-1][0])


def sample_sparse_topk_token_mx(
    logits_1d: mx.array,
    *,
    temp: float,
    top_p: float = 1.0,
    top_k: int = 20,
) -> mx.array:
    """Sample a scalar `int32` token on GPU using sparse top-k `argpartition` (zero full-vocab sort)."""
    tk_idx, tk_probs = extract_sparse_topk_rows(
        logits_1d.reshape(1, -1), temp=temp, top_k=top_k
    )
    idx_1d = tk_idx[0]
    p_1d = mx.where(mx.isfinite(tk_probs[0]), tk_probs[0], 0.0)
    if 0.0 < float(top_p) < 1.0 and int(p_1d.shape[0]) > 1:
        order = mx.argsort(-p_1d)
        sorted_p = p_1d[order]
        sorted_idx = idx_1d[order]
        cum = mx.cumsum(sorted_p)
        cum_prev = mx.concatenate([mx.zeros((1,), dtype=mx.float32), cum[:-1]])
        keep = cum_prev < float(top_p)
        p_filt = mx.where(keep, sorted_p, 0.0)
        p_filt = p_filt / mx.maximum(mx.sum(p_filt), mx.array(1e-12, dtype=mx.float32))
        log_p = mx.where(
            keep,
            mx.log(mx.maximum(p_filt, 1e-30)),
            mx.array(-float("inf"), dtype=mx.float32),
        )
        slot = mx.random.categorical(log_p)
        return sorted_idx[slot].astype(mx.int32)
    log_p = mx.log(mx.maximum(p_1d, 1e-30))
    slot = mx.random.categorical(log_p)
    return idx_1d[slot].astype(mx.int32)


def sample_single_logits_sparse(
    logits_1d: mx.array,
    *,
    temp: float,
    top_p: float = 1.0,
    top_k: int = 20,
    rng: Optional[Any] = None,
    extra_eval: Optional[Sequence[Any]] = None,
) -> int:
    """Sample one token from `[V]` logits using exact sparse top-k + CPU top-p."""
    tk_idx, tk_probs = extract_sparse_topk_rows(
        logits_1d.reshape(1, -1), temp=temp, top_k=top_k
    )
    if extra_eval:
        mx.eval(tk_idx, tk_probs, *extra_eval)
    else:
        mx.eval(tk_idx, tk_probs)
    ids, probs = sparse_dist_from_topk_row(
        tk_idx[0].tolist(), tk_probs[0].tolist(), top_p=top_p
    )
    return sample_sparse_dist(ids, probs, rng)


def _to_sparse_prob_map(dist: Any) -> Dict[int, float]:
    if isinstance(dist, dict):
        return {int(k): max(0.0, float(v)) for k, v in dist.items() if float(v) > 0.0}
    ids, probs = dist
    return {
        int(k): max(0.0, float(v))
        for k, v in zip(ids, probs)
        if float(v) > 0.0
    }


def verify_draft_dists_sampled_sparse(
    drafts: Sequence[int],
    target_dists: Sequence[Tuple[Sequence[int], Sequence[float]]],
    *,
    draft_dists: Optional[Sequence[Optional[Any]]] = None,
    rng: Optional[Any] = None,
) -> Tuple[int, int]:
    """Exact Leviathan/Chen rejection sampling over precomputed sparse `(ids, probs)` rows.

    Supports:
      - Pure point-mass drafts (`draft_dists=None`),
      - Pure neural sparse drafts (`draft_dists=[q_0, ..., q_{K-1}]`),
      - Mixed neural + chained N-gram tail (`draft_dists=[q_0, ..., q_{m-1}, None, ...]`).
    Every `None` entry in `draft_dists` is verified with the exact point-mass rule (`q = e_d`),
    preserving the exact target marginal distribution across both neural and chained positions.
    """
    n_acc = 0
    for j, d_tok in enumerate(drafts):
        d = int(d_tok)
        p_ids, p_probs = target_dists[j]
        p_map = {int(tid): float(pt) for tid, pt in zip(p_ids, p_probs)}
        p_d = p_map.get(d, 0.0)
        q_entry = None if draft_dists is None else draft_dists[j]

        if q_entry is None:
            # Exact point-mass rule (`q = e_d`): accept with prob `p_j(d)`,
            # on rejection sample from `(p_j - e_d)_+` (i.e. `p_j` with `d` zeroed).
            if p_d > 0.0 and _draw_uniform(rng) < p_d:
                n_acc += 1
            else:
                res_ids: List[int] = []
                res_probs: List[float] = []
                res_sum = 0.0
                for tid, pt in zip(p_ids, p_probs):
                    if int(tid) == d:
                        continue
                    if pt > 0.0:
                        res_ids.append(int(tid))
                        res_probs.append(float(pt))
                        res_sum += float(pt)
                if res_sum <= 1e-12:
                    return n_acc, d
                return n_acc, sample_sparse_dist(res_ids, res_probs, rng)
        else:
            # Exact Leviathan/Chen rule for sparse neural proposal `q_j`.
            q_map = _to_sparse_prob_map(q_entry)
            q_d = q_map.get(d, 0.0)
            if p_d > 0.0 and q_d > 0.0 and _draw_uniform(rng) < min(1.0, p_d / q_d):
                n_acc += 1
            else:
                # Residual support is strictly a subset of `p_j` (where `p_t > 0`)!
                res_ids = []
                res_probs = []
                res_sum = 0.0
                for tid, pt in zip(p_ids, p_probs):
                    diff = float(pt) - q_map.get(int(tid), 0.0)
                    if diff > 0.0:
                        res_ids.append(int(tid))
                        res_probs.append(diff)
                        res_sum += diff
                if res_sum > 1e-12:
                    return n_acc, sample_sparse_dist(res_ids, res_probs, rng)
                return n_acc, sample_sparse_dist(p_ids, p_probs, rng)

    b_ids, b_probs = target_dists[len(drafts)]
    return n_acc, sample_sparse_dist(b_ids, b_probs, rng)


def verify_draft_rows_sampled_sparse(
    rows_2d: mx.array,
    drafts: Sequence[int],
    *,
    draft_dists: Optional[Sequence[Optional[Any]]] = None,
    temp: float,
    top_p: float = 1.0,
    top_k: int = 20,
    rng: Optional[Any] = None,
    extra_eval: Optional[Sequence[Any]] = None,
) -> Tuple[int, int]:
    """Run ONE GPU sparse top-k extraction over `rows_2d [K+1, V]` and exact rejection sampling."""
    tk_idx, tk_probs = extract_sparse_topk_rows(rows_2d, temp=temp, top_k=top_k)
    if extra_eval:
        mx.eval(tk_idx, tk_probs, *extra_eval)
    else:
        mx.eval(tk_idx, tk_probs)
    idx_rows = tk_idx.tolist()
    prob_rows = tk_probs.tolist()
    target_dists = [
        sparse_dist_from_topk_row(idx_rows[r], prob_rows[r], top_p=top_p)
        for r in range(len(drafts) + 1)
    ]
    return verify_draft_dists_sampled_sparse(
        drafts,
        target_dists,
        draft_dists=draft_dists,
        rng=rng,
    )


def verify_point_mass_drafts_sampled_sparse(
    rows_2d: mx.array,
    drafts: Sequence[int],
    *,
    temp: float,
    top_p: float = 1.0,
    top_k: int = 20,
    rng: Optional[Any] = None,
    extra_eval: Optional[Sequence[Any]] = None,
) -> Tuple[int, int]:
    """Exact point-mass Leviathan/Chen rejection sampling using ONLY sparse top-k rows.

    Runs in O(K * top_k) microseconds on CPU instead of O(K * V) full-vocab argsort/cumsum.
    """
    return verify_draft_rows_sampled_sparse(
        rows_2d,
        drafts,
        draft_dists=None,
        temp=temp,
        top_p=top_p,
        top_k=top_k,
        rng=rng,
        extra_eval=extra_eval,
    )


# ==============================================================================
# 6. Dense Point-Mass Verification Fallback (`top_k <= 0` / `top_k > 256`)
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
    "SPARSE_TOPK_MAX",
    "DEFAULT_RAD1_MAX_INDEX_TOKENS",
    "rad1_max_index_tokens",
    "rad1_match_gate_enabled",
    "sparse_sample_enabled",
    "rad1_chain_enabled",
    "rad1_margin_cap_enabled",
    "rad1_multi_hit_enabled",
    "can_use_sparse_topk",
    "StatefulPromptLookup",
    "CrossRequestSessionIndex",
    "SourceReach",
    "EmpiricalSpecController",
    "propose_free_lookup",
    "propose_chain_suffix",
    "extract_sparse_topk_rows",
    "sparse_dist_from_topk_row",
    "sample_sparse_dist",
    "sample_sparse_topk_token_mx",
    "sample_single_logits_sparse",
    "verify_draft_dists_sampled_sparse",
    "verify_draft_rows_sampled_sparse",
    "verify_point_mass_drafts_sampled_sparse",
    "verify_point_mass_drafts_sampled",
]
