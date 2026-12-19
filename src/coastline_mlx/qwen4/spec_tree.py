"""Adaptive Speculative Verification Trees (`L <= 16`) & Online Acceptance Calibration.

Clean-room Python port of `oxil v0.1.9` (`spec_calibrator.rs`, `spec_tree.rs`,
`spec_tree_builder.rs`, `spec_tree_stochastic.rs`, `mtp_sampled.rs`, and
`oxil_qwen4.mm:build_qwen4_tree_meta`) for Coastline Qwen4 + DFlash2 + SAM:

  1. `VerifyBudget`: 5-parameter online damped-Newton logistic calibrator for
     DFlash2 (`EDGE_RING_CAP = 512`, `REFIT_INTERVAL = 8`, L2 ridge `2.0`,
     exact 5x5 Cholesky SPD solver) + 4-bucket conjugate Beta calibrator for
     SAM with `0.95` exponential forgetting above effective sample size `40`.
  2. `StepCosts`: Qwen4-35B-A3B 256-expert unique-expert latency model
     `u(l) = 256 * (1 - (248 / 256)^l)` separating `L <= 8` (1x BM=8 tile) vs
     `L = 9..16` (2x BM=8 tiles) with fast-GPU cold-start and growing-KV
     monotonicity guards, plus `cost_for_width(t, rad1_ctrl=...)` delegation to
     `EmpiricalSpecController` measured per-width cost ratios when available.
  3. `build_tree_schedule` + `reorder_light_first_dfs`: light-first DFS tree
     ordering guaranteeing `max_fork_slots <= 3` simultaneous live GDN fork
     slots for EVERY tree with `L <= 16`, while preserving original sibling
     `draft_rank` in `TreeNodeMeta`.
  4. `build_adaptive_spec_tree` & `build_stochastic_tree_unbiased`: unified
     best-first DFlash2 + SAM tree construction with hysteresis-guarded `T*`
     selection (`NARROW_SHRINK_HYSTERESIS = 1.03`, `WIDE_SWITCH_HYSTERESIS = 1.02`)
     and strictly `F_{j-1}`-measurable without-replacement Pass-2 stochastic
     sampling (`KL = 0`, zero retroactive truncation).
  5. `verify_greedy_tree_observed` & `verify_stochastic_tree`: 100% lossless
     greedy and Multi-Draft Leviathan tree verification (`draft_rank`-ordered,
     zero-residual guard, Rao-Blackwellized `EdgeObs` telemetry).
  6. `tree_row_seen_sets` & `penalize_tree_logits_rows`: tree-scoped ancestor
     `presence_penalty` so unrelated sibling branches NEVER leak penalties into
     each other.
"""

from __future__ import annotations

import heapq
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from coastline_mlx._device import is_apple_g13_gpu

# ==============================================================================
# 0. Feature Flags & Constants
# ==============================================================================

MAX_TREE_NODES: int = 16
MAX_CHILDREN: int = 4
MAX_FORK_SLOTS: int = 4
MIN_SLOT_SCORE: float = 0.008
WIDE_SWITCH_HYSTERESIS: float = 1.02
NARROW_SHRINK_HYSTERESIS: float = 1.03
STOCHASTIC_RESIDUAL_DISCOUNT: float = 0.70

EDGE_RING_CAP: int = 512
REFIT_INTERVAL: int = 8
NEWTON_RIDGE: float = 2.0
MIN_REFIT_SAMPLES: int = 12

_FALSY = frozenset({"0", "false", "no", "off"})


def spec_tree_enabled() -> bool:
    """Return True unless adaptive speculative trees are disabled via `COASTLINE_SPEC_TREE=0`."""
    raw = os.environ.get("COASTLINE_SPEC_TREE", "1").strip().lower()
    return raw not in _FALSY


def resolve_spec_tree_max_nodes(max_nodes: Optional[int] = None) -> int:
    """Resolve `COASTLINE_SPEC_TREE_MAX_NODES` (default `8` on G13, `16` otherwise; clamped to `2..16`)."""
    raw = os.environ.get("COASTLINE_SPEC_TREE_MAX_NODES") if max_nodes is None else str(max_nodes)
    if raw is None or raw.strip() == "" or raw.strip().lower() == "auto":
        val = 8 if is_apple_g13_gpu() else 16
    else:
        try:
            val = int(raw.strip())
        except ValueError:
            val = 8 if is_apple_g13_gpu() else 16
    return max(2, min(MAX_TREE_NODES, val))


def _draw_uniform(rng: Optional[Any]) -> float:
    if rng is None:
        return random.random()
    if hasattr(rng, "random"):
        return float(rng.random())
    if hasattr(rng, "next_unit"):
        return float(rng.next_unit())
    if callable(rng):
        return float(rng())
    raise TypeError(f"Unsupported rng object: {type(rng)!r}")


# ==============================================================================
# 1. Numerical & Bucket Helpers
# ==============================================================================


def prob_to_logit(p: float) -> float:
    """Convert probability `p` to clipped log-odds (`NaN`/`Inf` -> `0.0`)."""
    pf = float(p)
    if not math.isfinite(pf):
        return 0.0
    c = min(max(pf, 1e-4), 1.0 - 1e-4)
    return math.log(c / (1.0 - c))


def sigmoid_f64(z: float) -> float:
    """Numerically stable FP64 logistic sigmoid."""
    zf = float(z)
    if not math.isfinite(zf):
        if zf > 0.0:
            return 1.0
        if zf < 0.0:
            return 0.0
        return 0.5
    if zf >= 0.0:
        return 1.0 / (1.0 + math.exp(-zf))
    ez = math.exp(zf)
    return ez / (1.0 + ez)


def dflash_depth_bucket(slot: int) -> int:
    """Map DFlash2 proposal slot (`0..6`) to one of 4 depth calibration buckets (`0..3`)."""
    s = int(slot)
    if s <= 0:
        return 0
    if s == 1:
        return 1
    if s in (2, 3):
        return 2
    return 3


def sam_match_bucket(match_len: int) -> int:
    """Map SAM suffix match length to one of 4 Beta buckets (`0..4, 5..7, 8..11, >=12`)."""
    m = int(match_len)
    if m <= 4:
        return 0
    if m <= 7:
        return 1
    if m <= 11:
        return 2
    return 3


def unique_experts(l: int) -> float:
    """Expected unique routed MoE experts in Qwen4-35B-A3B (`256` total, `top_k = 8`)."""
    n = max(0, min(int(l), 64))
    miss = (248.0 / 256.0) ** n
    return 256.0 * (1.0 - miss)


def narrow_scale(l: int) -> float:
    """Relative verify latency scaling within a single `BM = 8` MMA tile (`L in 1..8`)."""
    u8 = unique_experts(8)
    clamped = max(1, min(8, int(l)))
    return 0.68 + 0.32 * (unique_experts(clamped) / u8)


def wide_scale(l: int) -> float:
    """Relative verify latency scaling within a 2x `BM = 8` MMA pass (`L in 9..16`)."""
    u12 = unique_experts(12)
    clamped = max(9, min(16, int(l)))
    return 0.60 + 0.40 * (unique_experts(clamped) / u12)


def solve_spd_5x5(
    mat: Sequence[Sequence[float]],
    rhs: Sequence[float],
) -> Optional[List[float]]:
    """Solve 5x5 symmetric positive-definite `mat * sol = rhs` via exact Cholesky decomposition.

    Returns `None` if any diagonal pivot is `<= 1e-12` or non-finite.
    """
    chol = [[0.0] * 5 for _ in range(5)]
    for row in range(5):
        for col in range(row + 1):
            acc = float(mat[row][col])
            for k in range(col):
                acc -= chol[row][k] * chol[col][k]
            if row == col:
                if acc <= 1e-12 or not math.isfinite(acc):
                    return None
                chol[row][col] = math.sqrt(acc)
            else:
                chol[row][col] = acc / chol[col][col]

    fwd = [0.0] * 5
    for row in range(5):
        acc = float(rhs[row])
        for k in range(row):
            acc -= chol[row][k] * fwd[k]
        fwd[row] = acc / chol[row][row]

    sol = [0.0] * 5
    for row in range(4, -1, -1):
        acc = fwd[row]
        for k in range(row + 1, 5):
            acc -= chol[k][row] * sol[k]
        sol[row] = acc / chol[row][row]

    if not all(math.isfinite(v) for v in sol):
        return None
    return sol


def softmax_scaled_f64(scores: Sequence[float], inv_t: float) -> List[float]:
    """Compute exact FP64 temperature-scaled softmax, immune to `NaN`/`-Inf` logits."""
    k = len(scores)
    if k == 0:
        return []
    max_v = -float("inf")
    for s in scores:
        sf = float(s)
        if math.isfinite(sf) and sf > max_v:
            max_v = sf
    if not math.isfinite(max_v):
        return [1.0 / float(k)] * k

    inv_tf = float(inv_t)
    probs = [0.0] * k
    total = 0.0
    for i, s in enumerate(scores):
        sf = float(s)
        if math.isfinite(sf):
            arg = (sf - max_v) * inv_tf
            if arg > 709.0:
                arg = 709.0
            e = math.exp(arg)
            if math.isfinite(e):
                probs[i] = e
                total += e
    if total > 0.0 and math.isfinite(total):
        inv_sum = 1.0 / total
        for i in range(k):
            probs[i] *= inv_sum
    else:
        uni = 1.0 / float(k)
        for i in range(k):
            probs[i] = uni
    return probs


# ==============================================================================
# 2. Exact FP64 Sparse Probability Distribution
# ==============================================================================


class SparseDist:
    """Exact `float64` sparse discrete probability distribution over token IDs."""

    __slots__ = ("entries", "_probs")

    def __init__(self, entries: Sequence[Tuple[int, float]]) -> None:
        self.entries: List[Tuple[int, float]] = [(int(tid), float(p)) for tid, p in entries]
        probs: Dict[int, float] = {}
        for tid, p in self.entries:
            if p > 0.0 and math.isfinite(p):
                probs[tid] = probs.get(tid, 0.0) + p
        self._probs: Dict[int, float] = probs

    @classmethod
    def from_pairs(cls, ids: Sequence[int], probs: Sequence[float]) -> "SparseDist":
        """Build a `SparseDist` from `(ids, probs)` clamping negative weights to `0.0`."""
        accum: Dict[int, float] = {}
        for tid, p in zip(ids, probs):
            pf = float(p)
            if not math.isfinite(pf) or pf < 0.0:
                pf = 0.0
            t = int(tid)
            accum[t] = accum.get(t, 0.0) + pf
        return cls(list(accum.items()))

    @classmethod
    def from_f64_pairs(
        cls,
        ids: Sequence[int],
        weights: Sequence[float],
    ) -> Optional["SparseDist"]:
        """Build an exact `float64`-normalized `SparseDist`, dropping non-positive/non-finite
        weights and summing duplicate token IDs so `prob_of()` and `sample()` match 1:1.

        Returns `None` when total positive finite weight is `<= 1e-15`.
        """
        accum: Dict[int, float] = {}
        total = 0.0
        for tid, w in zip(ids, weights):
            wf = float(w)
            if not math.isfinite(wf) or wf <= 0.0:
                continue
            t = int(tid)
            total += wf
            accum[t] = accum.get(t, 0.0) + wf
        if not math.isfinite(total) or total <= 1e-15 or not accum:
            return None
        inv = 1.0 / total
        return cls([(t, p * inv) for t, p in accum.items()])

    def prob_of(self, token_id: int) -> float:
        """Return exact FP64 probability assigned to `token_id` (`0.0` if outside support)."""
        return self._probs.get(int(token_id), 0.0)

    # Alias matching Rust `SparseDist::prob`.
    prob = prob_of

    def sample(self, rng: Optional[Any] = None) -> int:
        """Sample one token ID from `self` using `rng`."""
        u = _draw_uniform(rng)
        acc = 0.0
        last_pos: Optional[int] = None
        for tid, p in self.entries:
            if p <= 0.0 or not math.isfinite(p):
                continue
            last_pos = tid
            acc += p
            if u <= acc:
                return tid
        if last_pos is not None:
            return last_pos
        return self.entries[0][0] if self.entries else 0

    def residual_against(self, other: "SparseDist") -> Optional["SparseDist"]:
        """Return normalized `max(0, self - other)`, or `None` when residual mass is `<= 1e-15`."""
        out: List[Tuple[int, float]] = []
        total = 0.0
        for tid, p_t in self.entries:
            diff = p_t - other.prob_of(tid)
            if diff > 0.0 and math.isfinite(diff):
                total += diff
                out.append((tid, diff))
        if not math.isfinite(total) or total <= 1e-15 or not out:
            return None
        inv = 1.0 / total
        return SparseDist([(tid, w * inv) for tid, w in out])

    def excluding_token(self, tok: int) -> Optional["SparseDist"]:
        """Return normalized `self(v) * 1_{v != tok}`, or `None` when remaining mass is `<= 1e-15`."""
        excl = int(tok)
        out: List[Tuple[int, float]] = []
        total = 0.0
        for tid, p in self.entries:
            if tid != excl and p > 0.0 and math.isfinite(p):
                total += p
                out.append((tid, p))
        if not math.isfinite(total) or total <= 1e-15 or not out:
            return None
        inv = 1.0 / total
        return SparseDist([(tid, w * inv) for tid, w in out])

    def sample_residual(self, other: "SparseDist", rng: Optional[Any] = None) -> int:
        """Sample from `normalize(max(0, self - other))` (falling back to `self` if empty)."""
        res = self.residual_against(other)
        if res is None:
            return self.sample(rng)
        return res.sample(rng)

    def sample_excluding(self, tok: int, rng: Optional[Any] = None) -> int:
        """Sample from `normalize(self(v) * 1_{v != tok})` (falling back to `self` if empty)."""
        res = self.excluding_token(tok)
        if res is None:
            return self.sample(rng)
        return res.sample(rng)

    def __repr__(self) -> str:
        return f"SparseDist(len={len(self.entries)})"


# ==============================================================================
# 3. Provenance, Metadata, Schedule & SpecTreePlan
# ==============================================================================


@dataclass(frozen=True)
class EdgeSource:
    """Provenance of a speculative tree edge used for online `VerifyBudget` calibration."""

    kind: str  # "dflash" or "sam"
    depth_bucket: int = 0
    raw_logit: float = 0.0
    match_bucket: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("dflash", "sam"):
            raise ValueError(f"EdgeSource.kind must be 'dflash' or 'sam', got {self.kind!r}")

    @classmethod
    def dflash(cls, depth_bucket: int, raw_logit: float) -> "EdgeSource":
        return cls(kind="dflash", depth_bucket=int(depth_bucket), raw_logit=float(raw_logit))

    @classmethod
    def sam(cls, match_bucket: int) -> "EdgeSource":
        return cls(kind="sam", match_bucket=int(match_bucket))


@dataclass(frozen=True)
class EdgeObs:
    """Observed verification outcome for one reached tree edge (`prob_y in [0.0, 1.0]`)."""

    source: EdgeSource
    prob_y: float


@dataclass
class TreeNodeMeta:
    """Per-node verification and calibration metadata aligned with `SpecTreePlan.tokens`."""

    draft_rank: int = 0
    draft_dist: Optional[SparseDist] = None
    source: Optional[EdgeSource] = None


def build_tree_schedule(
    parents: Sequence[int],
) -> Tuple[List[int], List[int], List[int], List[int], int]:
    """Compute exact `(depths, ancestor_masks, load_slots, save_slots, max_fork_slots)`.

    Exact Python equivalent of `oxil_qwen4.mm:build_qwen4_tree_meta`:
      - Requires `1 <= len(parents) <= 16`, `parents[0] == -1`, and `0 <= parents[i] < i`.
      - `depths[0] == 0`, `depths[i] == depths[parents[i]] + 1`.
      - `ancestor_masks[0] == 1`, `ancestor_masks[i] == ancestor_masks[parents[i]] | (1 << i)`.
      - `load_slots[i]`: `-1` when sequential (`i == 0` or `parents[i] == i - 1`), else the
        saved fork slot `0..3` holding `parents[i]`'s GDN state.
      - `save_slots[i]`: fork slot `0..3` to save node `i`'s state if `i` has `>= 2` children
        or has `1` child not immediately at `i + 1`; else `-1`.
      - Frees a parent's fork slot as soon as its remaining unvisited child count hits `0`,
        BEFORE allocating a save slot for node `i`.
    """
    n = len(parents)
    if n == 0 or n > MAX_TREE_NODES:
        raise ValueError(f"SpecTreePlan length must be in 1..={MAX_TREE_NODES}, got {n}")
    p_list = [int(p) for p in parents]
    if p_list[0] != -1:
        raise ValueError(f"SpecTreePlan root parent must be -1, got {p_list[0]}")

    depths = [0] * n
    ancestor_masks = [0] * n
    load_slots = [-1] * n
    save_slots = [-1] * n
    rem_ch = [0] * n

    ancestor_masks[0] = 1
    for i in range(1, n):
        pu = p_list[i]
        if pu < 0 or pu >= i:
            raise ValueError(f"SpecTreePlan parent[{i}]={pu} must satisfy 0 <= p < {i}")
        depths[i] = depths[pu] + 1
        ancestor_masks[i] = ancestor_masks[pu] | (1 << i)
        rem_ch[pu] += 1

    slot_of = [-1] * n
    slot_busy = [False] * MAX_FORK_SLOTS
    max_fork_slots = 0

    for i in range(n):
        if i > 0:
            pu = p_list[i]
            if pu != i - 1:
                if slot_of[pu] < 0:
                    raise ValueError(f"Missing saved fork slot for parent {pu} at node {i}")
                load_slots[i] = slot_of[pu]
            rem_ch[pu] -= 1
            if rem_ch[pu] == 0 and slot_of[pu] >= 0:
                slot_busy[slot_of[pu]] = False
                slot_of[pu] = -1

        next_not_child = (i + 1 >= n) or (p_list[i + 1] != i)
        need_save = (rem_ch[i] >= 2) or (rem_ch[i] == 1 and next_not_child)
        if need_save:
            chosen = -1
            for s in range(MAX_FORK_SLOTS):
                if not slot_busy[s]:
                    chosen = s
                    break
            if chosen < 0:
                raise ValueError(
                    f"SpecTreePlan exceeds {MAX_FORK_SLOTS} simultaneous live fork slots"
                )
            slot_busy[chosen] = True
            slot_of[i] = chosen
            save_slots[i] = chosen
            if chosen + 1 > max_fork_slots:
                max_fork_slots = chosen + 1

    return depths, ancestor_masks, load_slots, save_slots, max_fork_slots


@dataclass
class SpecTreePlan:
    """Flat topological speculative verification tree (`1 <= L <= 16`) + GDN fork schedule."""

    tokens: List[int]
    parents: List[int]
    depths: List[int]
    ancestor_masks: List[int]
    load_slots: List[int]
    save_slots: List[int]
    max_fork_slots: int
    meta: List[TreeNodeMeta] = field(default_factory=list)
    is_tree: bool = False

    @classmethod
    def from_linear(
        cls,
        tokens: Sequence[int],
        meta: Optional[Sequence[TreeNodeMeta]] = None,
    ) -> "SpecTreePlan":
        """Create a pure-linear verification plan (`is_tree == False`, `max_fork_slots == 0`)."""
        toks = [int(t) for t in tokens]
        n = len(toks)
        if n == 0:
            raise ValueError("SpecTreePlan.from_linear requires at least 1 token")
        parents = [-1] + list(range(n - 1))
        if n <= MAX_TREE_NODES:
            depths, ancestor_masks, load_slots, save_slots, max_fork_slots = build_tree_schedule(
                parents
            )
        else:
            depths = list(range(n))
            ancestor_masks = [(1 << (i + 1)) - 1 for i in range(n)]
            load_slots = [-1] * n
            save_slots = [-1] * n
            max_fork_slots = 0
        if meta is not None:
            meta_list = list(meta)
            if len(meta_list) != n:
                raise ValueError(f"SpecTreePlan meta length {len(meta_list)} != tokens length {n}")
        else:
            meta_list = [TreeNodeMeta() for _ in range(n)]
        return cls(
            tokens=toks,
            parents=parents,
            depths=depths,
            ancestor_masks=ancestor_masks,
            load_slots=load_slots,
            save_slots=save_slots,
            max_fork_slots=max_fork_slots,
            meta=meta_list,
            is_tree=False,
        )

    @classmethod
    def from_tree(
        cls,
        tokens: Sequence[int],
        parents: Sequence[int],
        meta: Optional[Sequence[TreeNodeMeta]] = None,
    ) -> "SpecTreePlan":
        """Create a `SpecTreePlan` from arbitrary valid topological parent pointers (`L <= 16`)."""
        toks = [int(t) for t in tokens]
        p_list = [int(p) for p in parents]
        n = len(toks)
        if n != len(p_list):
            raise ValueError(f"SpecTreePlan tokens length {n} != parents length {len(p_list)}")
        depths, ancestor_masks, load_slots, save_slots, max_fork_slots = build_tree_schedule(p_list)
        if meta is not None:
            meta_list = list(meta)
            if len(meta_list) != n:
                raise ValueError(f"SpecTreePlan meta length {len(meta_list)} != tokens length {n}")
        else:
            meta_list = [TreeNodeMeta() for _ in range(n)]
        is_tree = any(p_list[i] != i - 1 for i in range(1, n))
        return cls(
            tokens=toks,
            parents=p_list,
            depths=depths,
            ancestor_masks=ancestor_masks,
            load_slots=load_slots,
            save_slots=save_slots,
            max_fork_slots=max_fork_slots,
            meta=meta_list,
            is_tree=is_tree,
        )

    def max_depth(self) -> int:
        """Return maximum depth (`>= 0`, i.e., max draft tokens acceptable along any branch)."""
        return max(self.depths) if self.depths else 0

    def is_linear_prefix(self, commit_indices: Sequence[int]) -> bool:
        """Return True iff `commit_indices` is a contiguous linear prefix `[0, 1, ..., k-1]`."""
        k = len(commit_indices)
        if k > len(self.tokens):
            return False
        for i, idx in enumerate(commit_indices):
            if int(idx) != i:
                return False
            if i > 0 and self.parents[i] != i - 1:
                return False
        return True

    def ancestor_path(self, node_idx: int) -> List[int]:
        """Return chronological root-to-node index path `[0, ..., node_idx]`."""
        u = int(node_idx)
        if u < 0 or u >= len(self.tokens):
            raise IndexError(f"node_idx {u} out of range for SpecTreePlan of length {len(self.tokens)}")
        rev: List[int] = []
        cur = u
        while cur >= 0:
            rev.append(cur)
            if cur == 0:
                break
            p = self.parents[cur]
            if p < 0 or p >= cur:
                break
            cur = p
        rev.reverse()
        return rev


def reorder_light_first_dfs(
    tokens: Sequence[int],
    parents: Sequence[int],
    meta: Optional[Sequence[TreeNodeMeta]] = None,
) -> SpecTreePlan:
    """Reorder a rooted tree into light-first pre-order DFS (smallest subtrees first, heaviest last).

    Mathematically bounds simultaneous live GDN fork slots to `<= floor(log2(L - 1)) <= 3`
    for EVERY tree with `L <= 16`, while preserving original sibling `draft_rank` (and
    `draft_dist` / `source`) in `TreeNodeMeta`.
    """
    n = len(tokens)
    if n == 0 or n > MAX_TREE_NODES:
        raise ValueError(f"reorder_light_first_dfs requires 1 <= L <= {MAX_TREE_NODES}, got {n}")
    if len(parents) != n:
        raise ValueError(f"tokens length {n} != parents length {len(parents)}")
    if meta is not None and len(meta) != n:
        raise ValueError(f"tokens length {n} != meta length {len(meta)}")

    p_list = [-1 if (p is None or int(p) < 0) else int(p) for p in parents]
    if p_list[0] != -1:
        raise ValueError(f"Root parent must be -1, got {p_list[0]}")

    children: List[List[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        pu = p_list[i]
        if pu < 0 or pu >= i:
            raise ValueError(f"parent[{i}]={pu} must satisfy 0 <= p < {i}")
        children[pu].append(i)

    sub_size = [1] * n
    for i in range(n - 1, 0, -1):
        sub_size[p_list[i]] += sub_size[i]

    for ch in children:
        ch.sort(key=lambda idx: (sub_size[idx], idx))

    order: List[int] = []
    stack: List[int] = [0]
    while stack:
        u = stack.pop()
        order.append(u)
        for c in reversed(children[u]):
            stack.append(c)

    old_to_new = [0] * n
    for new_i, old_i in enumerate(order):
        old_to_new[old_i] = new_i

    new_tokens = [int(tokens[old_i]) for old_i in order]
    new_parents = [
        -1 if p_list[old_i] < 0 else old_to_new[p_list[old_i]]
        for old_i in order
    ]
    if meta is not None:
        new_meta = [
            TreeNodeMeta(
                draft_rank=int(meta[old_i].draft_rank),
                draft_dist=meta[old_i].draft_dist,
                source=meta[old_i].source,
            )
            for old_i in order
        ]
    else:
        new_meta = [TreeNodeMeta() for _ in range(n)]

    return SpecTreePlan.from_tree(new_tokens, new_parents, new_meta)


# ==============================================================================
# 4. Online Acceptance Calibrator (`VerifyBudget`) & Latency Model (`StepCosts`)
# ==============================================================================


class VerifyBudget:
    """Online 5-param damped-Newton logistic calibrator (`DFlash2`) + 4-bucket Beta (`SAM`)."""

    def __init__(self, is_stochastic: bool = False) -> None:
        self.is_stochastic: bool = bool(is_stochastic)
        if self.is_stochastic:
            self.prior: List[float] = [0.35, 1.05, 0.85, 0.65, 0.45]
            self.sam_alpha: List[float] = [1.8, 3.0, 4.5, 6.0]
            self.sam_beta: List[float] = [3.2, 2.0, 1.5, 1.2]
        else:
            self.prior = [0.85, 0.20, 0.05, -0.10, -0.25]
            self.sam_alpha = [2.5, 4.0, 5.5, 7.0]
            self.sam_beta = [2.5, 1.5, 1.0, 0.8]
        self.weights: List[float] = list(self.prior)
        self._ring: List[Tuple[int, float, float]] = []
        self._ring_pos: int = 0
        self._steps_since_fit: int = 0

    def predict_dflash(self, depth_bucket: int, raw_prob: float) -> float:
        """Predict calibrated conditional acceptance probability for a DFlash2 edge."""
        logit_q = prob_to_logit(raw_prob)
        b = max(0, min(3, int(depth_bucket)))
        z = self.weights[0] * logit_q + self.weights[1 + b]
        return min(max(sigmoid_f64(z), 0.005), 0.995)

    def predict_sam(self, match_bucket: int) -> float:
        """Predict calibrated conditional acceptance probability for a SAM edge."""
        b = max(0, min(3, int(match_bucket)))
        a = self.sam_alpha[b]
        denom = a + self.sam_beta[b]
        p = (a / denom) if (denom > 0.0 and math.isfinite(denom)) else 0.5
        return min(max(p, 0.05), 0.97)

    def observe_step(self, obs: Sequence[EdgeObs]) -> None:
        """Incorporate observed edge outcomes from one verify step and periodically refit via Newton."""
        if not obs:
            return
        added_df = False
        for o in obs:
            py = float(o.prob_y)
            if not math.isfinite(py):
                continue
            y = min(max(py, 0.0), 1.0)
            src = o.source
            if src.kind == "dflash":
                rl = float(src.raw_logit)
                if not math.isfinite(rl):
                    continue
                sample = (
                    max(0, min(3, int(src.depth_bucket))),
                    min(max(rl, -9.0), 9.0),
                    y,
                )
                if len(self._ring) < EDGE_RING_CAP:
                    self._ring.append(sample)
                else:
                    self._ring[self._ring_pos] = sample
                    self._ring_pos = (self._ring_pos + 1) % EDGE_RING_CAP
                added_df = True
            else:
                b = max(0, min(3, int(src.match_bucket)))
                if self.sam_alpha[b] + self.sam_beta[b] > 40.0:
                    self.sam_alpha[b] *= 0.95
                    self.sam_beta[b] *= 0.95
                self.sam_alpha[b] += y
                self.sam_beta[b] += 1.0 - y

        if added_df:
            self._steps_since_fit += 1
            if self._steps_since_fit >= REFIT_INTERVAL and len(self._ring) >= MIN_REFIT_SAMPLES:
                self._steps_since_fit = 0
                self._refit_newton()

    def _refit_newton(self) -> None:
        w = list(self.weights)
        prior = self.prior
        slope_min = 0.0 if self.is_stochastic else 0.20

        for _ in range(4):
            grad = [NEWTON_RIDGE * (w[i] - prior[i]) for i in range(5)]
            hess = [[0.0] * 5 for _ in range(5)]
            for i in range(5):
                hess[i][i] = NEWTON_RIDGE

            w0 = w[0]
            for db, x, y in self._ring:
                b = 1 + db
                p = sigmoid_f64(w0 * x + w[b])
                err = p - y
                var = max(p * (1.0 - p), 1e-6)
                grad[0] += err * x
                grad[b] += err
                vx = var * x
                hess[0][0] += vx * x
                hess[0][b] += vx
                hess[b][0] += vx
                hess[b][b] += var

            delta = solve_spd_5x5(hess, grad)
            if delta is None:
                break
            max_step = max(abs(d) for d in delta)
            scale = (1.0 / max_step) if max_step > 1.0 else 1.0
            for i in range(5):
                w[i] -= delta[i] * scale
            w[0] = min(max(w[0], slope_min), 2.50)
            for i in range(1, 5):
                w[i] = min(max(w[i], -3.0), 3.0)
            if max_step < 1e-4:
                break

        if all(math.isfinite(v) for v in w):
            self.weights = w


class StepCosts:
    """Online MoE-aware step-latency estimator separating `L <= 8` vs `L = 9..16`.

    Also delegates to `EmpiricalSpecController`'s measured per-width cost ratios via
    `cost_for_width(t, rad1_ctrl=...)` whenever warm measurements are present.
    """

    def __init__(self) -> None:
        self.draft_ms: float = 4.5
        self.narrow_verify_ms: float = 32.0
        self.wide_verify_ms: float = 40.96
        self.draft_samples: int = 0
        self.narrow_samples: int = 0
        self.wide_samples: int = 0

    def observe_draft(self, ms: float) -> None:
        val = float(ms)
        if not math.isfinite(val) or val <= 0.0:
            return
        c = min(max(val, 0.2), 100.0)
        if self.draft_samples == 0:
            self.draft_ms = c
        else:
            self.draft_ms = 0.80 * self.draft_ms + 0.20 * c
        self.draft_samples += 1

    def observe_verify(self, tree_len: int, ms: float) -> None:
        val = float(ms)
        tl = int(tree_len)
        if not math.isfinite(val) or val <= 0.0 or tl <= 0:
            return
        c = min(max(val, 1.0), 500.0)
        if tl <= 8:
            norm = c / narrow_scale(tl)
            if self.narrow_samples == 0:
                self.narrow_verify_ms = norm
            else:
                self.narrow_verify_ms = 0.80 * self.narrow_verify_ms + 0.20 * norm
            self.narrow_samples += 1
            if self.wide_samples == 0:
                self.wide_verify_ms = self.narrow_verify_ms * 1.28
        else:
            norm = c / wide_scale(tl)
            if self.wide_samples == 0:
                self.wide_verify_ms = norm
            else:
                self.wide_verify_ms = 0.80 * self.wide_verify_ms + 0.20 * norm
            self.wide_samples += 1
            if self.narrow_samples == 0:
                # Fast-GPU cold-start guard: if a wide tree ran first, immediately scale
                # narrow below wide so narrow is never locked out on fast Apple Silicon GPUs.
                self.narrow_verify_ms = max(self.wide_verify_ms / 1.28, 1.0)

    def cost_ms(self, tree_len: int) -> float:
        """Predicted total step latency (`draft_ms + verify_ms(T)`) in milliseconds."""
        tl = max(1, int(tree_len))
        if tl <= 8:
            verify = self.narrow_verify_ms * narrow_scale(tl)
        else:
            # Growing-KV monotonicity guard: 2x BM=8 wide pass can never undercut narrow.
            eff_wide = max(self.wide_verify_ms, self.narrow_verify_ms * 1.05)
            verify = eff_wide * wide_scale(tl)
        return max(self.draft_ms + verify, 0.5)

    def cost_for_width(self, t: int, rad1_ctrl: Optional[Any] = None) -> float:
        """Return expected step cost for verify width `t`, preferring `EmpiricalSpecController`
        measured per-width cost ratios when available.
        """
        tl = max(1, int(t))
        if rad1_ctrl is None:
            return self.cost_ms(tl)

        ratios = getattr(rad1_ctrl, "_ratios", None)
        if not isinstance(ratios, dict) or not ratios:
            return self.cost_ms(tl)

        plain_sec = getattr(rad1_ctrl, "_plain_sec", None)
        base_ms = (
            float(plain_sec) * 1000.0
            if (plain_sec is not None and math.isfinite(float(plain_sec)) and float(plain_sec) > 1e-6)
            else 10.0
        )

        draft_r = 0.0
        if hasattr(rad1_ctrl, "neural_draft_cost_ratio"):
            try:
                dr = float(rad1_ctrl.neural_draft_cost_ratio())
                if math.isfinite(dr) and dr >= 0.0:
                    draft_r = dr
            except Exception:
                draft_r = self.draft_ms / max(base_ms, 1e-6)
        else:
            draft_r = self.draft_ms / max(base_ms, 1e-6)

        if tl == 1:
            return max((draft_r + 1.0) * base_ms, 0.5)

        if tl in ratios:
            entry = ratios[tl]
            r_val = float(entry[0]) if isinstance(entry, tuple) else float(entry)
            if math.isfinite(r_val) and r_val > 0.0:
                return max((draft_r + max(1.0, r_val)) * base_ms, 0.5)

        measured_narrow: List[Tuple[int, float]] = []
        measured_wide: List[Tuple[int, float]] = []
        for w, entry in ratios.items():
            rv = float(entry[0]) if isinstance(entry, tuple) else float(entry)
            if not math.isfinite(rv) or rv <= 0.0:
                continue
            wi = int(w)
            if 2 <= wi <= 8:
                measured_narrow.append((wi, max(1.0, rv)))
            elif wi > 8:
                measured_wide.append((wi, max(1.0, rv)))

        if tl <= 8:
            if measured_narrow:
                w0, r0 = min(measured_narrow, key=lambda item: (abs(item[0] - tl), -item[0]))
                ver_r = max(1.0, r0 * (narrow_scale(tl) / narrow_scale(w0)))
            elif measured_wide:
                w0, r0 = min(measured_wide, key=lambda item: item[0])
                norm_n = max((r0 / wide_scale(w0)) / 1.28, 1.0)
                ver_r = max(1.0, norm_n * narrow_scale(tl))
            else:
                return self.cost_ms(tl)
        else:
            narrow_ref: Optional[float] = None
            if measured_narrow:
                wn, rn = max(measured_narrow, key=lambda item: item[0])
                narrow_ref = rn / narrow_scale(wn)
            if measured_wide:
                w0, r0 = min(measured_wide, key=lambda item: (abs(item[0] - tl), item[0]))
                wide_norm = r0 / wide_scale(w0)
                if narrow_ref is not None:
                    wide_norm = max(wide_norm, narrow_ref * 1.05)
                ver_r = max(1.0, wide_norm * wide_scale(tl))
            elif narrow_ref is not None:
                ver_r = max(1.0, (narrow_ref * 1.28) * wide_scale(tl))
            else:
                return self.cost_ms(tl)

        return max((draft_r + ver_r) * base_ms, 0.5)


# ==============================================================================
# 5. Adaptive Speculative Tree Builders (Greedy / Pass-1 & Unbiased Stochastic)
# ==============================================================================


@dataclass
class _PendingChild:
    token: int
    dflash_cand: Optional[int]
    sam_idx: Optional[int]
    cond_prob: float
    draft_rank: int
    source: EdgeSource


@dataclass
class _GrowNode:
    token: int
    parent: Optional[int]
    depth: int
    reach_prob: float
    draft_rank: int
    draft_dist: Optional[SparseDist]
    source: Optional[EdgeSource]
    pending: List[_PendingChild] = field(default_factory=list)
    next_pending: int = 0


def _normalize_pair_scores(
    pair_scores: Any,
    slots: int,
    k: int,
) -> Optional[np.ndarray]:
    if slots <= 0 or k <= 0 or pair_scores is None:
        return None
    arr = np.asarray(pair_scores, dtype=np.float32)
    need = slots * k * k
    if arr.size < need:
        return None
    if arr.ndim == 3 and arr.shape[0] >= slots and arr.shape[1] == k and arr.shape[2] == k:
        return arr[:slots]
    return arr.reshape(-1)[:need].reshape(slots, k, k)


def _generate_greedy_children(
    cand_ids_row: Sequence[int],
    probs: Sequence[float],
    db: int,
    sam_next: Optional[Tuple[int, int, int]],
    budget: VerifyBudget,
) -> List[_PendingChild]:
    k = len(cand_ids_row)
    order = sorted(
        range(k),
        key=lambda c: (-probs[c] if math.isfinite(probs[c]) else float("inf"), c),
    )
    out: List[_PendingChild] = []
    seen_toks: Set[int] = set()
    rem_mass = 0.995

    for c in order[:MAX_CHILDREN]:
        pc = probs[c]
        if not math.isfinite(pc) or pc < 0.015 or rem_mass < 0.015:
            break
        tok = int(cand_ids_row[c])
        if tok in seen_toks:
            continue
        seen_toks.add(tok)
        p_cal = min(budget.predict_dflash(db, pc), rem_mass)
        rem_mass = max(rem_mass - p_cal, 0.0)
        out.append(
            _PendingChild(
                token=tok,
                dflash_cand=c,
                sam_idx=None,
                cond_prob=p_cal,
                draft_rank=len(out),
                source=EdgeSource.dflash(db, prob_to_logit(pc)),
            )
        )

    if sam_next is not None:
        mlen, nsi, sam_tok = sam_next
        mb = sam_match_bucket(mlen)
        p_sam = budget.predict_sam(mb)
        existing: Optional[_PendingChild] = None
        for ch in out:
            if ch.token == sam_tok:
                existing = ch
                break
        if existing is not None:
            existing.sam_idx = nsi
            if p_sam > existing.cond_prob:
                existing.cond_prob += min(p_sam - existing.cond_prob, rem_mass)
        elif len(out) < MAX_CHILDREN and rem_mass >= 0.015:
            out.append(
                _PendingChild(
                    token=sam_tok,
                    dflash_cand=None,
                    sam_idx=nsi,
                    cond_prob=min(p_sam, rem_mass),
                    draft_rank=len(out),
                    source=EdgeSource.sam(mb),
                )
            )
        elif out and p_sam > out[-1].cond_prob * 1.15:
            last = out[-1]
            out[-1] = _PendingChild(
                token=sam_tok,
                dflash_cand=None,
                sam_idx=nsi,
                cond_prob=min(p_sam, rem_mass + last.cond_prob),
                draft_rank=last.draft_rank,
                source=EdgeSource.sam(mb),
            )

    out.sort(key=lambda ch: -ch.cond_prob)
    for idx, ch in enumerate(out):
        ch.draft_rank = idx
    return out


def _generate_greedy_children_for_node(
    parent_depth: int,
    parent_dflash_cand: Optional[int],
    parent_sam_idx: Optional[int],
    unary_logits: Sequence[Sequence[float]],
    cand_ids: Sequence[Sequence[int]],
    pair_arr: Optional[np.ndarray],
    sam_peek: Optional[Tuple[int, Sequence[int]]],
    budget: VerifyBudget,
    temperature: float,
    depth_cap: int,
) -> List[_PendingChild]:
    if parent_depth >= depth_cap:
        return []
    slots = min(len(cand_ids), len(unary_logits))
    k = len(cand_ids[0]) if slots > 0 else 0
    can_dflash = (
        k > 0
        and pair_arr is not None
        and parent_depth < slots
        and (parent_depth == 0 or parent_dflash_cand is not None)
    )

    sam_next: Optional[Tuple[int, int, int]] = None
    if sam_peek is not None:
        mlen, sam_toks = sam_peek
        if parent_depth == 0:
            nsi: Optional[int] = 0
        elif parent_sam_idx is not None:
            nsi = parent_sam_idx + 1
        else:
            nsi = None
        if nsi is not None and 0 <= nsi < len(sam_toks):
            sam_next = (int(mlen), nsi, int(sam_toks[nsi]))

    if not can_dflash:
        if sam_next is None:
            return []
        mlen, nsi, tok = sam_next
        mb = sam_match_bucket(mlen)
        return [
            _PendingChild(
                token=tok,
                dflash_cand=None,
                sam_idx=nsi,
                cond_prob=budget.predict_sam(mb),
                draft_rank=0,
                source=EdgeSource.sam(mb),
            )
        ]

    assert pair_arr is not None
    slot = parent_depth
    prev_c = 0 if parent_dflash_cand is None else parent_dflash_cand
    u_row = unary_logits[slot]
    p_row = pair_arr[slot, prev_c]
    row_scores = [float(u_row[c]) + float(p_row[c]) for c in range(k)]
    inv_t = (1.0 / max(float(temperature), 1e-5)) if temperature > 0.0 else 1.0
    probs = softmax_scaled_f64(row_scores, inv_t)
    return _generate_greedy_children(
        cand_ids[slot],
        probs,
        dflash_depth_bucket(slot),
        sam_next,
        budget,
    )


def _push_next_pending(
    nodes: List[_GrowNode],
    idx: int,
    heap: List[Tuple[float, int, int]],
) -> None:
    node = nodes[idx]
    if node.next_pending < len(node.pending):
        slot = node.next_pending
        score = node.reach_prob * node.pending[slot].cond_prob
        if math.isfinite(score) and score >= MIN_SLOT_SCORE:
            heapq.heappush(heap, (-score, idx, slot))


def _build_deterministic_nodes(
    cur_tok: int,
    unary_logits: Sequence[Sequence[float]],
    cand_ids: Sequence[Sequence[int]],
    pair_arr: Optional[np.ndarray],
    sam_peek: Optional[Tuple[int, Sequence[int]]],
    budget: VerifyBudget,
    temperature: float,
    cap: int,
    depth_cap: int,
) -> List[_GrowNode]:
    root_pending = _generate_greedy_children_for_node(
        0,
        None,
        None,
        unary_logits,
        cand_ids,
        pair_arr,
        sam_peek,
        budget,
        temperature,
        depth_cap,
    )
    nodes: List[_GrowNode] = [
        _GrowNode(
            token=int(cur_tok),
            parent=None,
            depth=0,
            reach_prob=1.0,
            draft_rank=0,
            draft_dist=None,
            source=None,
            pending=root_pending,
            next_pending=0,
        )
    ]

    heap: List[Tuple[float, int, int]] = []
    _push_next_pending(nodes, 0, heap)

    while len(nodes) < cap and heap:
        neg_score, parent_idx, child_slot = heapq.heappop(heap)
        score = -neg_score
        if not math.isfinite(score) or score < MIN_SLOT_SCORE:
            break
        parent_node = nodes[parent_idx]
        child = parent_node.pending[child_slot]
        parent_node.next_pending = child_slot + 1
        _push_next_pending(nodes, parent_idx, heap)

        new_depth = parent_node.depth + 1
        child_pending = _generate_greedy_children_for_node(
            new_depth,
            child.dflash_cand,
            child.sam_idx,
            unary_logits,
            cand_ids,
            pair_arr,
            sam_peek,
            budget,
            temperature,
            depth_cap,
        )
        new_idx = len(nodes)
        nodes.append(
            _GrowNode(
                token=child.token,
                parent=parent_idx,
                depth=new_depth,
                reach_prob=score,
                draft_rank=child.draft_rank,
                draft_dist=None,
                source=child.source,
                pending=child_pending,
                next_pending=0,
            )
        )
        _push_next_pending(nodes, new_idx, heap)

    return nodes


def _select_optimal_tree_size(
    nodes: Sequence[_GrowNode],
    costs: StepCosts,
    rad1_ctrl: Optional[Any] = None,
) -> int:
    n = len(nodes)
    if n <= 2:
        return n
    narrow_max = min(n, 8)
    exp_toks = 1.0
    best_narrow_t = narrow_max
    best_narrow_rate = -1.0
    narrow_full_rate = 0.0
    best_wide_t = 0
    best_wide_rate = -1.0

    for i in range(1, n):
        t = i + 1
        rp = nodes[i].reach_prob
        if math.isfinite(rp):
            exp_toks += max(rp, 0.0)
        rate = exp_toks / costs.cost_for_width(t, rad1_ctrl=rad1_ctrl)
        if t <= 8:
            if rate > best_narrow_rate:
                best_narrow_rate = rate
                best_narrow_t = t
            if t == narrow_max:
                narrow_full_rate = rate
        elif rate > best_wide_rate:
            best_wide_rate = rate
            best_wide_t = t

    if best_narrow_rate <= narrow_full_rate * NARROW_SHRINK_HYSTERESIS:
        chosen_narrow = narrow_max
        chosen_narrow_rate = narrow_full_rate
    else:
        chosen_narrow = best_narrow_t
        chosen_narrow_rate = best_narrow_rate

    if best_wide_t > 8 and best_wide_rate > chosen_narrow_rate * WIDE_SWITCH_HYSTERESIS:
        return best_wide_t
    return chosen_narrow


def _nodes_to_reordered_plan(nodes: Sequence[_GrowNode]) -> SpecTreePlan:
    tokens = [gn.token for gn in nodes]
    parents = [-1 if gn.parent is None else gn.parent for gn in nodes]
    meta = [
        TreeNodeMeta(
            draft_rank=gn.draft_rank,
            draft_dist=gn.draft_dist,
            source=gn.source,
        )
        for gn in nodes
    ]
    return reorder_light_first_dfs(tokens, parents, meta)


def build_adaptive_spec_tree(
    cur_tok: int,
    unary_logits: Sequence[Sequence[float]],
    cand_ids: Sequence[Sequence[int]],
    pair_scores: Any,
    budget: VerifyBudget,
    costs: StepCosts,
    *,
    sam_peek: Optional[Tuple[int, Sequence[int]]] = None,
    max_nodes: int = 8,
    depth_cap: int = 7,
    temp: float = 0.0,
    rad1_ctrl: Optional[Any] = None,
    rng: Optional[Any] = None,
) -> SpecTreePlan:
    """Build an online-calibrated best-first `DFlash2 + SAM` speculative tree (`L <= 16`).

    Picks `T* = argmax E[accepted(T)] / cost(T)` with `NARROW_SHRINK_HYSTERESIS = 1.03` and
    `WIDE_SWITCH_HYSTERESIS = 1.02`, and reorders into light-first DFS (`max_fork_slots <= 3`).

    When `temp > 0.0` and `rng is not None`, delegates Pass 2 to `build_stochastic_tree_unbiased`
    for strictly `F_{j-1}`-measurable (`KL = 0`) sampling without replacement.
    """
    cap = min(max(int(max_nodes), 1), MAX_TREE_NODES)
    d_cap = min(max(int(depth_cap), 0), MAX_TREE_NODES - 1)
    if cap <= 1 or d_cap == 0:
        return SpecTreePlan.from_linear([int(cur_tok)])

    slots = min(len(cand_ids), len(unary_logits))
    k = len(cand_ids[0]) if slots > 0 else 0
    pair_arr = _normalize_pair_scores(pair_scores, slots, k)
    eff_temp = max(float(temp), 0.0)

    det_nodes = _build_deterministic_nodes(
        cur_tok,
        unary_logits,
        cand_ids,
        pair_arr,
        sam_peek,
        budget,
        eff_temp,
        cap,
        d_cap,
    )
    if len(det_nodes) <= 1:
        return SpecTreePlan.from_linear([int(cur_tok)])

    target_t = min(_select_optimal_tree_size(det_nodes, costs, rad1_ctrl=rad1_ctrl), cap)
    if eff_temp > 0.0 and rng is not None:
        return _build_stochastic_pass2(
            cur_tok,
            unary_logits,
            cand_ids,
            pair_arr,
            sam_peek,
            budget,
            eff_temp,
            target_t,
            d_cap,
            rng,
        )

    return _nodes_to_reordered_plan(det_nodes[:target_t])


# ------------------------------------------------------------------------------
# Pass-2 Strictly F_{j-1}-Measurable Stochastic Tree Builder (KL = 0)
# ------------------------------------------------------------------------------


@dataclass
class _NextStochSlot:
    kind: str  # "dflash" or "sam"
    marginal: float
    q_dist: Optional[SparseDist] = None
    e_acc: float = 0.0
    mb: int = 0
    nsi: int = 0
    tok: int = 0
    p_sam: float = 0.0


@dataclass
class _StochNodeState:
    depth: int
    db: int
    cand_ids: List[int]
    base_probs: List[float]
    rem_probs: List[float]
    df_drawn: int
    max_df: int
    sam_next: Optional[Tuple[int, int, int]]
    sam_emitted: bool
    cond_fail: float
    draft_count: int
    next_slot: Optional[_NextStochSlot] = None


def _init_stoch_state(
    depth: int,
    dflash_cand: Optional[int],
    sam_idx: Optional[int],
    unary_logits: Sequence[Sequence[float]],
    cand_ids: Sequence[Sequence[int]],
    pair_arr: Optional[np.ndarray],
    sam_peek: Optional[Tuple[int, Sequence[int]]],
    temperature: float,
    depth_cap: int,
) -> _StochNodeState:
    sam_next: Optional[Tuple[int, int, int]] = None
    if depth < depth_cap and sam_peek is not None:
        mlen, sam_toks = sam_peek
        nsi: Optional[int] = 0 if depth == 0 else (sam_idx + 1 if sam_idx is not None else None)
        if nsi is not None and 0 <= nsi < len(sam_toks):
            sam_next = (int(mlen), nsi, int(sam_toks[nsi]))

    slots = min(len(cand_ids), len(unary_logits))
    k = len(cand_ids[0]) if slots > 0 else 0
    can_dflash = (
        depth < depth_cap
        and k > 0
        and pair_arr is not None
        and depth < slots
        and (depth == 0 or dflash_cand is not None)
    )
    if can_dflash:
        assert pair_arr is not None
        prev_c = 0 if dflash_cand is None else dflash_cand
        u_row = unary_logits[depth]
        p_row = pair_arr[depth, prev_c]
        row_scores = [float(u_row[c]) + float(p_row[c]) for c in range(k)]
        probs_f64 = softmax_scaled_f64(row_scores, 1.0 / max(float(temperature), 1e-5))
        c_ids = [int(x) for x in cand_ids[depth]]
        base_probs = list(probs_f64)
        rem_probs = list(probs_f64)
        max_df = 3 if sam_next is not None else MAX_CHILDREN
    else:
        c_ids = []
        base_probs = []
        rem_probs = []
        max_df = 0

    return _StochNodeState(
        depth=depth,
        db=dflash_depth_bucket(depth),
        cand_ids=c_ids,
        base_probs=base_probs,
        rem_probs=rem_probs,
        df_drawn=0,
        max_df=max_df,
        sam_next=sam_next,
        sam_emitted=False,
        cond_fail=1.0,
        draft_count=0,
        next_slot=None,
    )


def _prepare_next_stoch_slot(st: _StochNodeState, budget: VerifyBudget) -> None:
    st.next_slot = None
    if st.draft_count >= MAX_CHILDREN or st.cond_fail < 0.02:
        return
    if st.df_drawn < st.max_df and st.rem_probs:
        rem_sum = sum(v for v in st.rem_probs if math.isfinite(v) and v > 0.0)
        if rem_sum >= 0.02:
            q_dist = SparseDist.from_f64_pairs(st.cand_ids, st.rem_probs)
            if q_dist is not None:
                e_acc = 0.0
                for c, rp in enumerate(st.rem_probs):
                    if not math.isfinite(rp) or rp <= 0.0:
                        continue
                    q_c = rp / rem_sum
                    base_acc = budget.predict_dflash(st.db, st.base_probs[c])
                    if st.df_drawn == 0:
                        step_acc = base_acc
                    else:
                        step_acc = min(max(base_acc * STOCHASTIC_RESIDUAL_DISCOUNT, 0.01), 0.90)
                    e_acc += q_c * step_acc
                e_acc = min(max(e_acc, 0.005), 0.995)
                st.next_slot = _NextStochSlot(
                    kind="dflash",
                    marginal=st.cond_fail * e_acc,
                    q_dist=q_dist,
                    e_acc=e_acc,
                )
                return

    if st.sam_next is not None and not st.sam_emitted:
        mlen, nsi, sam_tok = st.sam_next
        mb = sam_match_bucket(mlen)
        p_sam = budget.predict_sam(mb)
        marginal = st.cond_fail * p_sam
        if marginal >= 0.015:
            st.next_slot = _NextStochSlot(
                kind="sam",
                marginal=marginal,
                mb=mb,
                nsi=nsi,
                tok=sam_tok,
                p_sam=p_sam,
            )


def _push_stoch_frontier(
    nodes: Sequence[_GrowNode],
    states: Sequence[_StochNodeState],
    idx: int,
    heap: List[Tuple[float, int, int]],
) -> None:
    slot = states[idx].next_slot
    if slot is not None:
        score = nodes[idx].reach_prob * slot.marginal
        if math.isfinite(score) and score >= MIN_SLOT_SCORE:
            heapq.heappush(heap, (-score, idx, states[idx].draft_count))


def _build_stochastic_pass2(
    cur_tok: int,
    unary_logits: Sequence[Sequence[float]],
    cand_ids: Sequence[Sequence[int]],
    pair_arr: Optional[np.ndarray],
    sam_peek: Optional[Tuple[int, Sequence[int]]],
    budget: VerifyBudget,
    temperature: float,
    target_t: int,
    depth_cap: int,
    rng: Any,
) -> SpecTreePlan:
    if target_t <= 1:
        return SpecTreePlan.from_linear([int(cur_tok)])

    nodes: List[_GrowNode] = [
        _GrowNode(
            token=int(cur_tok),
            parent=None,
            depth=0,
            reach_prob=1.0,
            draft_rank=0,
            draft_dist=None,
            source=None,
        )
    ]
    root_st = _init_stoch_state(
        0, None, None, unary_logits, cand_ids, pair_arr, sam_peek, temperature, depth_cap
    )
    _prepare_next_stoch_slot(root_st, budget)
    states: List[_StochNodeState] = [root_st]

    heap: List[Tuple[float, int, int]] = []
    _push_stoch_frontier(nodes, states, 0, heap)

    while len(nodes) < target_t and heap:
        neg_score, u, _child_slot = heapq.heappop(heap)
        score = -neg_score
        if not math.isfinite(score) or score < MIN_SLOT_SCORE:
            break
        st = states[u]
        slot = st.next_slot
        st.next_slot = None
        if slot is None:
            continue

        parent_reach = nodes[u].reach_prob
        new_depth = st.depth + 1
        rank = st.draft_count

        if slot.kind == "dflash":
            assert slot.q_dist is not None
            q_dist = slot.q_dist
            drawn_id = q_dist.sample(rng)
            best_c: Optional[int] = None
            raw_q = 0.0
            for c, cid in enumerate(st.cand_ids):
                if cid == drawn_id:
                    if best_c is None or st.base_probs[c] > raw_q:
                        best_c = c
                        raw_q = st.base_probs[c]
                    st.rem_probs[c] = 0.0

            child_sam_idx: Optional[int] = None
            if st.sam_next is not None and st.sam_next[2] == drawn_id:
                child_sam_idx = st.sam_next[1]
                st.sam_emitted = True

            st.df_drawn += 1
            st.draft_count += 1
            st.cond_fail = max(st.cond_fail * (1.0 - slot.e_acc), 0.0)
            tok = drawn_id
            child_df_cand = best_c
            reach_val = parent_reach * slot.marginal
            draft_dist: Optional[SparseDist] = q_dist
            source = EdgeSource.dflash(st.db, prob_to_logit(raw_q))
        else:
            st.sam_emitted = True
            st.draft_count += 1
            st.cond_fail = max(st.cond_fail * (1.0 - slot.p_sam), 0.0)
            tok = slot.tok
            child_df_cand = None
            child_sam_idx = slot.nsi
            reach_val = parent_reach * slot.marginal
            draft_dist = None
            source = EdgeSource.sam(slot.mb)

        new_idx = len(nodes)
        nodes.append(
            _GrowNode(
                token=tok,
                parent=u,
                depth=new_depth,
                reach_prob=reach_val,
                draft_rank=rank,
                draft_dist=draft_dist,
                source=source,
            )
        )

        _prepare_next_stoch_slot(st, budget)
        _push_stoch_frontier(nodes, states, u, heap)

        child_st = _init_stoch_state(
            new_depth,
            child_df_cand,
            child_sam_idx,
            unary_logits,
            cand_ids,
            pair_arr,
            sam_peek,
            temperature,
            depth_cap,
        )
        _prepare_next_stoch_slot(child_st, budget)
        states.append(child_st)
        _push_stoch_frontier(nodes, states, new_idx, heap)

    # Zero retroactive truncation: every committed node was decided strictly BEFORE drawing!
    return _nodes_to_reordered_plan(nodes)


def build_stochastic_tree_unbiased(
    cur_tok: int,
    unary_logits: Sequence[Sequence[float]],
    cand_ids: Sequence[Sequence[int]],
    pair_scores: Any,
    budget: VerifyBudget,
    costs: StepCosts,
    *,
    rng: Any,
    sam_peek: Optional[Tuple[int, Sequence[int]]] = None,
    max_nodes: int = 8,
    depth_cap: int = 7,
    temp: float = 1.0,
    rad1_ctrl: Optional[Any] = None,
) -> SpecTreePlan:
    """Pass-1 deterministic `target_t` selection + Pass-2 strictly `F_{j-1}`-measurable
    (`KL = 0`) sampling without replacement (`STOCHASTIC_RESIDUAL_DISCOUNT = 0.70`,
    zero retroactive truncation).
    """
    cap = min(max(int(max_nodes), 1), MAX_TREE_NODES)
    d_cap = min(max(int(depth_cap), 0), MAX_TREE_NODES - 1)
    if cap <= 1 or d_cap == 0:
        return SpecTreePlan.from_linear([int(cur_tok)])

    eff_temp = max(float(temp), 1e-5)
    slots = min(len(cand_ids), len(unary_logits))
    k = len(cand_ids[0]) if slots > 0 else 0
    pair_arr = _normalize_pair_scores(pair_scores, slots, k)

    # Pass 1: purely deterministic `target_t` (independent of `rng` draws).
    det_nodes = _build_deterministic_nodes(
        cur_tok,
        unary_logits,
        cand_ids,
        pair_arr,
        sam_peek,
        budget,
        eff_temp,
        cap,
        d_cap,
    )
    if len(det_nodes) <= 1:
        return SpecTreePlan.from_linear([int(cur_tok)])
    target_t = min(_select_optimal_tree_size(det_nodes, costs, rad1_ctrl=rad1_ctrl), cap)

    # Pass 2: strictly F_{j-1}-measurable without-replacement sampling.
    return _build_stochastic_pass2(
        cur_tok,
        unary_logits,
        cand_ids,
        pair_arr,
        sam_peek,
        budget,
        eff_temp,
        target_t,
        d_cap,
        rng,
    )


# ==============================================================================
# 6. Lossless Greedy & Exact Multi-Draft Leviathan Stochastic Tree Verifiers
# ==============================================================================


def verify_greedy_tree_observed(
    plan: SpecTreePlan,
    target_preds: Sequence[int],
) -> Tuple[List[int], int, List[EdgeObs]]:
    """Verify `plan` in greedy mode and record exact Bernoulli `EdgeObs` on every reached edge.

    Walks `plan.parents` starting from `u = 0` and returns `(commit_indices, bonus_or_fix, edge_obs)`
    where `commit_indices[0] == 0` and indices are strictly ascending.
    """
    n = len(plan.tokens)
    if n == 0 or len(plan.parents) != n or len(plan.meta) != n or len(target_preds) < n:
        raise ValueError(
            f"verify_greedy_tree_observed length mismatch: "
            f"tokens={n}, parents={len(plan.parents)}, meta={len(plan.meta)}, preds={len(target_preds)}"
        )

    commit_indices: List[int] = [0]
    edge_obs: List[EdgeObs] = []
    u = 0

    while True:
        pred = int(target_preds[u])
        matched: Optional[int] = None
        for c in range(u + 1, n):
            if plan.parents[c] != u:
                continue
            hit = int(plan.tokens[c]) == pred
            src = plan.meta[c].source
            if src is not None:
                edge_obs.append(EdgeObs(source=src, prob_y=1.0 if hit else 0.0))
            if hit and matched is None:
                matched = c
        if matched is not None:
            u = matched
            commit_indices.append(u)
            continue
        return commit_indices, pred, edge_obs


def verify_stochastic_tree(
    plan: SpecTreePlan,
    target_dists: Sequence[SparseDist],
    *,
    rng: Any,
) -> Tuple[List[int], int, List[EdgeObs]]:
    """Exact zero-bias Multi-Draft Leviathan verification over an arbitrary speculative tree (`KL = 0`).

    Sorts children of each visited node by original `draft_rank` (invariant to light-first DFS
    reordering!), sequentially tests each child against the running residual distribution
    (`residual_against` for stochastic `DFlash2`, `excluding_token` for point-mass `SAM`, with
    zero-residual guard), and emits Rao-Blackwellized `EdgeObs` ONLY for `step_j == 0` or
    `EdgeSource.kind == "sam"`.
    """
    n = len(plan.tokens)
    if n == 0 or len(plan.parents) != n or len(plan.meta) != n or len(target_dists) < n:
        raise ValueError(
            f"verify_stochastic_tree length mismatch: "
            f"tokens={n}, parents={len(plan.parents)}, meta={len(plan.meta)}, dists={len(target_dists)}"
        )

    commit_indices: List[int] = [0]
    edge_obs: List[EdgeObs] = []
    u = 0

    while True:
        children = [c for c in range(u + 1, n) if plan.parents[c] == u]
        if not children:
            bonus = target_dists[u].sample(rng)
            return commit_indices, bonus, edge_obs

        children.sort(key=lambda c: (plan.meta[c].draft_rank, c))

        cur_r = target_dists[u]
        accepted_child: Optional[int] = None

        for step_j, c in enumerate(children):
            tok = int(plan.tokens[c])
            p_t = cur_r.prob_of(tok)
            meta_c = plan.meta[c]

            if meta_c.draft_dist is not None:
                q_t = meta_c.draft_dist.prob_of(tok)
                if q_t <= 0.0:
                    accepted = False
                    rb_y = 0.0
                else:
                    rb_y = min(max(p_t / q_t, 0.0), 1.0)
                    accepted = p_t > 0.0 and (p_t >= q_t or _draw_uniform(rng) * q_t < p_t)
            else:
                rb_y = min(max(p_t, 0.0), 1.0)
                accepted = p_t > 0.0 and (p_t >= 1.0 - 1e-12 or _draw_uniform(rng) < p_t)

            if meta_c.source is not None and (step_j == 0 or meta_c.source.kind == "sam"):
                edge_obs.append(EdgeObs(source=meta_c.source, prob_y=rb_y))

            if accepted:
                accepted_child = c
                break

            next_r = (
                cur_r.residual_against(meta_c.draft_dist)
                if meta_c.draft_dist is not None
                else cur_r.excluding_token(tok)
            )
            if next_r is not None:
                cur_r = next_r
            else:
                if p_t > 0.0:
                    accepted_child = c
                break

        if accepted_child is not None:
            u = accepted_child
            commit_indices.append(u)
        else:
            fix = cur_r.sample(rng)
            return commit_indices, fix, edge_obs


# ==============================================================================
# 7. Tree-Scoped Ancestor `presence_penalty` Helpers
# ==============================================================================


def tree_row_seen_sets(
    plan: SpecTreePlan,
    base_seen: Optional[Set[int]] = None,
) -> List[Set[int]]:
    """Compute per-node seen-token sets `base_seen U {tokens[v] : v != 0 on path 0 -> ... -> u}`.

    Ensures sibling branches NEVER leak presence penalty tokens into one another!
    """
    base: Set[int] = {int(t) for t in base_seen} if base_seen else set()
    n = len(plan.tokens)
    row_seens: List[Set[int]] = []
    for u in range(n):
        if u == 0:
            row_seens.append(set(base))
        else:
            p = plan.parents[u]
            s = set(row_seens[p]) if 0 <= p < u else set(base)
            s.add(int(plan.tokens[u]))
            row_seens.append(s)
    return row_seens


def penalize_tree_logits_rows(
    logits: Any,
    plan: SpecTreePlan,
    base_seen: Optional[Set[int]],
    presence_penalty: float,
) -> Any:
    """Apply exact tree-scoped `presence_penalty` per row of `logits` (`[L, V]` or `[1, L, V]`).

    Supports both `numpy.ndarray` (pure CPU) and `mlx.core.array` inputs without leaking
    tokens across sibling branches.
    """
    pen = float(presence_penalty or 0.0)
    if pen == 0.0 or not math.isfinite(pen):
        return logits

    row_seens = tree_row_seen_sets(plan, base_seen)
    n = len(plan.tokens)

    if isinstance(logits, np.ndarray):
        squeeze_b = logits.ndim == 3 and logits.shape[0] == 1
        arr = logits[0] if squeeze_b else logits
        if arr.ndim != 2 or arr.shape[0] != n:
            raise ValueError(
                f"penalize_tree_logits_rows expects [L, V] or [1, L, V] with L={n}, got {logits.shape}"
            )
        out = arr.astype(np.float32, copy=True) if arr.dtype != np.float64 else arr.copy()
        vocab = int(out.shape[1])
        for r in range(n):
            seen_r = row_seens[r]
            if not seen_r:
                continue
            valid_ids = [t for t in seen_r if 0 <= t < vocab]
            if valid_ids:
                out[r, valid_ids] -= pen
        return out[None, :, :] if squeeze_b else out

    # MLX array path (lazy import keeps module pure-CPU friendly when MLX is unused)
    import mlx.core as mx
    from coastline_mlx.mtp import _apply_presence_penalty

    squeeze_b = logits.ndim == 3 and int(logits.shape[0]) == 1
    rows_2d = logits[0] if squeeze_b else logits
    if rows_2d.ndim != 2 or int(rows_2d.shape[0]) != n:
        raise ValueError(
            f"penalize_tree_logits_rows expects [L, V] or [1, L, V] with L={n}, got {logits.shape}"
        )
    pen_rows = [_apply_presence_penalty(rows_2d[r], row_seens[r], pen) for r in range(n)]
    stacked = mx.stack(pen_rows, axis=0)
    return stacked[None, :, :] if squeeze_b else stacked


__all__ = [
    "MAX_TREE_NODES",
    "MAX_CHILDREN",
    "MAX_FORK_SLOTS",
    "MIN_SLOT_SCORE",
    "WIDE_SWITCH_HYSTERESIS",
    "NARROW_SHRINK_HYSTERESIS",
    "STOCHASTIC_RESIDUAL_DISCOUNT",
    "EDGE_RING_CAP",
    "REFIT_INTERVAL",
    "NEWTON_RIDGE",
    "MIN_REFIT_SAMPLES",
    "spec_tree_enabled",
    "resolve_spec_tree_max_nodes",
    "prob_to_logit",
    "sigmoid_f64",
    "dflash_depth_bucket",
    "sam_match_bucket",
    "unique_experts",
    "narrow_scale",
    "wide_scale",
    "solve_spd_5x5",
    "softmax_scaled_f64",
    "SparseDist",
    "EdgeSource",
    "EdgeObs",
    "TreeNodeMeta",
    "SpecTreePlan",
    "build_tree_schedule",
    "reorder_light_first_dfs",
    "VerifyBudget",
    "StepCosts",
    "build_adaptive_spec_tree",
    "build_stochastic_tree_unbiased",
    "verify_greedy_tree_observed",
    "verify_stochastic_tree",
    "tree_row_seen_sets",
    "penalize_tree_logits_rows",
]
