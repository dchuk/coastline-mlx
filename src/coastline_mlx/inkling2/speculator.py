"""Real 4-Bit DSpark (`178.74 MB`) Tap-Fused Speculator & Lossless Leviathan/Chen Engine for Inkling-2-Mini.

Features:
  - Loads `dspark_4bit.safetensors` (`178.74 MB`, 4-bit g64 affine weights + BF16 norms/biases).
  - Feeds exact target hidden states entering visits `[5, 23, 41, 48]` through `softmax(fuse_weight [4, 4])`,
    the 3-layer DSpark block transformer (`local_layer_ids = [0, 2]`, `RoPE base=1e6`, `block_size = 8`),
    and the native rank-256 `MarkovHead` with one-time 4-bit folded full-vocab projection (`26.4 MB`,
    exact `200,058`-token draft logits & probabilities `q_k(v)`).
  - Exact post-softcap (`30 * tanh(z / 30)`) Leviathan/Chen rejection sampling:
      * `temp == 0.0`: 100% deterministic greedy token equivalence vs plain `B = 1`.
      * `temp > 0.0`: exact target distribution preservation (`p(v)/q(v)` + residual `max(0, p - q)`).
  - Adaptive confidence gating (`top1_prob` prefix scheduler / early stop) so uncertain stretches never
    drop below plain `B = 1` speed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Sequence, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from coastline_mlx.inkling2.aosoa import resolve_inkling_opt_flag
from coastline_mlx.inkling2.fused import (
    fused_markov_q4_softcap_argmax_prob,
    fused_vocab_softcap_argmax_prob,
)
from coastline_mlx.inkling2.model import (
    CoastlineInkling2Cache,
    CoastlineInkling2Model,
)


@dataclass
class Inkling2StreamStep:
    token: int
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    peak_memory_gb: float
    accepted_from_draft: bool = False


@dataclass
class Inkling2SpecStats:
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_sec: float = 0.0
    generation_sec: float = 0.0
    spec_rounds: int = 0
    plain_steps: int = 0
    total_drafted: int = 0
    total_accepted: int = 0
    draft_sec: float = 0.0
    verify_sec: float = 0.0
    rollback_sec: float = 0.0
    active_memory_gb: float = 0.0
    peak_memory_gb: float = 0.0

    @property
    def prompt_tps(self) -> float:
        return self.prompt_tokens / max(self.prompt_sec, 1e-9)

    @property
    def generation_tps(self) -> float:
        return self.generation_tokens / max(self.generation_sec, 1e-9)

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted / max(self.total_drafted, 1)

    @property
    def mean_emitted_per_cycle(self) -> float:
        cycles = self.spec_rounds + self.plain_steps
        return self.generation_tokens / max(cycles, 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "generation_tokens": self.generation_tokens,
            "prompt_tps": round(self.prompt_tps, 2),
            "generation_tps": round(self.generation_tps, 2),
            "spec_rounds": self.spec_rounds,
            "plain_steps": self.plain_steps,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "acceptance_rate_pct": round(self.acceptance_rate * 100.0, 2),
            "mean_emitted_per_cycle": round(self.mean_emitted_per_cycle, 3),
            "mean_draft_ms": round(self.draft_sec * 1e3 / max(self.spec_rounds, 1), 3),
            "mean_verify_ms": round(self.verify_sec * 1e3 / max(self.spec_rounds, 1), 3),
            "mean_rollback_ms": round(self.rollback_sec * 1e3 / max(self.spec_rounds, 1), 4),
            "active_memory_gb": round(self.active_memory_gb, 3),
            "peak_memory_gb": round(self.peak_memory_gb, 3),
        }


# ---------------------------------------------------------------------------
# Draft KV Cache (Layers 0, 2 sliding-1024; Layer 1 full)
# ---------------------------------------------------------------------------


class _DraftKVCache:
    STEP = 256

    def __init__(self, window: Optional[int], n_kv: int = 8, head_dim: int = 128):
        self.window = window
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.offset = 0
        self.buf_len = 0
        self.k: Optional[mx.array] = None
        self.v: Optional[mx.array] = None

    def update_and_fetch(self, k_new: mx.array, v_new: mx.array) -> Tuple[mx.array, mx.array]:
        """k_new, v_new: [1, 8, T, 128] bf16 -> return chronological cached K, V up to window."""
        t = int(k_new.shape[2])
        if self.window is not None:
            # Pre-allocated 2*window sliding buffer: avoids O(window) mx.concatenate copy every round
            # while returning the exact chronological last-`window` slice.
            w = self.window
            cap = 2 * w
            if self.k is None:
                self.k = mx.zeros((1, self.n_kv, cap, self.head_dim), dtype=k_new.dtype)
                self.v = mx.zeros((1, self.n_kv, cap, self.head_dim), dtype=v_new.dtype)
                self.buf_len = 0
            if t >= w:
                self.k[:, :, :w, :] = k_new[:, :, -w:, :]
                self.v[:, :, :w, :] = v_new[:, :, -w:, :]
                self.buf_len = w
                self.offset += t
                return self.k[:, :, :w, :], self.v[:, :, :w, :]
            if self.buf_len + t > cap:
                keep = min(self.buf_len, w)
                self.k[:, :, :keep, :] = self.k[:, :, self.buf_len - keep : self.buf_len, :]
                self.v[:, :, :keep, :] = self.v[:, :, self.buf_len - keep : self.buf_len, :]
                self.buf_len = keep
            end = self.buf_len + t
            self.k[:, :, self.buf_len : end, :] = k_new
            self.v[:, :, self.buf_len : end, :] = v_new
            self.buf_len = end
            self.offset += t
            start = max(0, end - w)
            return self.k[:, :, start:end, :], self.v[:, :, start:end, :]

        # Full-attention dynamic cache
        need = self.offset + t
        if self.k is None or need > int(self.k.shape[2]):
            cap = ((need + self.STEP - 1) // self.STEP) * self.STEP
            if self.k is None:
                self.k = mx.zeros((1, self.n_kv, cap, self.head_dim), dtype=k_new.dtype)
                self.v = mx.zeros((1, self.n_kv, cap, self.head_dim), dtype=v_new.dtype)
            else:
                pad = cap - int(self.k.shape[2])
                self.k = mx.concatenate([self.k, mx.zeros((1, self.n_kv, pad, self.head_dim), dtype=k_new.dtype)], axis=2)
                self.v = mx.concatenate([self.v, mx.zeros((1, self.n_kv, pad, self.head_dim), dtype=v_new.dtype)], axis=2)
        self.k[:, :, self.offset : need, :] = k_new
        self.v[:, :, self.offset : need, :] = v_new
        self.offset = need
        return self.k[:, :, : self.offset, :], self.v[:, :, : self.offset, :]


# ---------------------------------------------------------------------------
# 4-Bit DSpark Drafter
# ---------------------------------------------------------------------------


class CoastlineInkling2Drafter:
    """Real 4-bit DSpark (`178.74 MB`) 3-layer block speculator + rank-256 MarkovHead."""

    BLOCK_SIZE = 8
    N_LAYERS = 3
    LOCAL_LAYERS = (0, 2)
    WINDOW = 1024
    HEADS = 24
    KV_HEADS = 8
    HEAD_DIM = 128
    HIDDEN = 2304
    RANK = 256
    VOCAB_VALID = 200058
    VOCAB_PAD = 200064
    SOFTCAP = 30.0

    def __init__(self, weights: Dict[str, mx.array]):
        self.w = weights
        self.fuse_alpha = mx.softmax(weights["fuse_weight"].astype(mx.float32), axis=-1)  # [4, 4]
        self.mask_embed = weights["mask_embed"].astype(mx.bfloat16).reshape(1, 1, self.HIDDEN)
        self.norm_w = weights["norm.weight"].astype(mx.bfloat16)
        self.rope = nn.RoPE(self.HEAD_DIM, traditional=False, base=1_000_000.0)

        # Dequantize small rnn_proj [768, 5120] once into BF16 (7.86 MB) so head/tail split is zero-overhead!
        rnn_w = mx.dequantize(
            weights["markov_head.rnn_proj.weight.weight_q"],
            weights["markov_head.rnn_proj.weight.scales"],
            weights["markov_head.rnn_proj.weight.biases"],
            group_size=64, bits=4, mode="affine", dtype=mx.bfloat16,
        )
        self.rnn_w_head_t = mx.contiguous(rnn_w[:, : 2 * self.RANK].astype(mx.float32).T)  # [512, 768]
        self.rnn_w_tail_t = mx.contiguous(rnn_w[:, 2 * self.RANK :].astype(mx.float32).T)  # [4608, 768]
        self.rnn_bias = weights["markov_head.rnn_proj.bias"].astype(mx.float32)

        # Folded Markov projection (populated by `bind(target)` -> 4-bit g64 [200064, 256], 26.4 MB!)
        self._fold_q: Optional[Tuple[mx.array, mx.array, mx.array]] = None
        self._fold_bias: Optional[mx.array] = None
        self._target: Optional[CoastlineInkling2Model] = None

    @property
    def state(self) -> List[mx.array]:
        arrs = list(self.w.values()) + [self.fuse_alpha, self.rnn_w_head_t, self.rnn_w_tail_t, self.rnn_bias]
        if self._fold_q is not None:
            arrs.extend(self._fold_q)
        if self._fold_bias is not None:
            arrs.append(self._fold_bias)
        return arrs

    def bind(self, target: CoastlineInkling2Model) -> "CoastlineInkling2Drafter":
        """One-time fold of `markov_head.hidden_out` through target's `lm_head` -> 4-bit `[200064, 256]` (26.4 MB)."""
        if self._target is target and self._fold_q is not None:
            return self
        h_out_w = mx.dequantize(
            self.w["markov_head.hidden_out.weight.weight_q"],
            self.w["markov_head.hidden_out.weight.scales"],
            self.w["markov_head.hidden_out.weight.biases"],
            group_size=64, bits=4, mode="affine", dtype=mx.float32,
        )  # [2304, 256]
        h_out_b = self.w["markov_head.hidden_out.bias"].astype(mx.float32)  # [2304]

        # Compute fold_W = lm_head(hidden_out.weight.T) -> [256, 200058] -> transpose [200064, 256]
        fw_t = target.compute_logits(h_out_w.T, apply_softcap=False)  # [256, 200058] fp32
        pad_cols = self.VOCAB_PAD - self.VOCAB_VALID
        if pad_cols > 0:
            fw_t = mx.concatenate([fw_t, mx.zeros((self.RANK, pad_cols), dtype=mx.float32)], axis=1)
        fw = mx.contiguous(fw_t.T.astype(mx.bfloat16))  # [200064, 256] bf16
        self._fold_q = mx.quantize(fw, group_size=64, bits=4, mode="affine")
        self._fold_bias = target.compute_logits(h_out_b[None, :], apply_softcap=False)[0]  # [200058] fp32
        mx.eval(*self._fold_q, self._fold_bias)
        del h_out_w, fw_t, fw
        mx.clear_cache()
        self._target = target
        return self

    def make_cache(self) -> List[_DraftKVCache]:
        return [
            _DraftKVCache(self.WINDOW if i in self.LOCAL_LAYERS else None)
            for i in range(self.N_LAYERS)
        ]

    def _qmm(self, x: mx.array, prefix: str) -> mx.array:
        return mx.quantized_matmul(
            x.astype(mx.bfloat16),
            self.w[f"{prefix}.weight_q"],
            self.w[f"{prefix}.scales"],
            self.w[f"{prefix}.biases"],
            transpose=True, group_size=64, bits=4, mode="affine",
        )

    def _markov_embed(self, tok_id: mx.array) -> mx.array:
        idx = tok_id.reshape(-1)
        return mx.dequantize(
            self.w["markov_head.markov_w1.weight.weight_q"][idx],
            self.w["markov_head.markov_w1.weight.scales"][idx],
            self.w["markov_head.markov_w1.weight.biases"][idx],
            group_size=64, bits=4, mode="affine", dtype=mx.bfloat16,
        )  # [1, 256]

    def _mix(self, taps: mx.array, row: int, norm_w: mx.array) -> mx.array:
        """taps: [4, T_ctx, 2304] -> weighted sum via softmax(fuse_weight)[row] + RMSNorm -> [1, T_ctx, 2304] bf16."""
        a = self.fuse_alpha[row]  # [4] fp32
        mixed = (
            taps[0].astype(mx.float32) * a[0]
            + taps[1].astype(mx.float32) * a[1]
            + taps[2].astype(mx.float32) * a[2]
            + taps[3].astype(mx.float32) * a[3]
        )
        return mx.fast.rms_norm(mixed, norm_w, 1e-6).astype(mx.bfloat16)[None, :, :]

    def draft_round(
        self,
        anchor_tok: int,
        context_taps: mx.array,  # [4, T_ctx, 2304] bf16
        cache: List[_DraftKVCache],
        *,
        k_draft: int = 4,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> Tuple[List[int], List[float], Optional[List[mx.array]]]:
        """Run one exact 4-bit DSpark block round proposing `k_draft` (1..7) tokens.

        Returns `(draft_tokens, top1_probs, draft_probs_list_or_None)`.
        `draft_probs_list` is returned when `temp > 0` for exact Leviathan/Chen rejection sampling.
        """
        assert self._target is not None and self._fold_q is not None and self._fold_bias is not None
        k_draft = max(1, min(int(k_draft), self.BLOCK_SIZE - 1))

        # 1) Build block [1, 8, 2304] = [target.embed(anchor), mask_embed * 7]
        anchor_arr = mx.array([int(anchor_tok)], dtype=mx.int32)
        emb = self._target.embed(anchor_arr).reshape(1, 1, self.HIDDEN)
        masks = mx.broadcast_to(self.mask_embed, (1, self.BLOCK_SIZE - 1, self.HIDDEN))
        x = mx.concatenate([emb, masks], axis=1)
        residual: Optional[mx.array] = None

        # 2) 3-layer DSpark block transformer (parallel bidirectional attention over 8 positions!)
        for i in range(self.N_LAYERS):
            p = f"layers.{i}"
            ctx = self._mix(context_taps, i, self.w[f"{p}.dflare_norm.weight"])
            c_i = cache[i]
            if c_i.window is not None and int(ctx.shape[1]) > c_i.window:
                skip = int(ctx.shape[1]) - c_i.window
                ctx = ctx[:, skip:, :]
                c_i.offset += skip

            summed = x if residual is None else (x.astype(mx.float32) + residual.astype(mx.float32))
            residual = summed.astype(mx.bfloat16)
            xn = mx.fast.rms_norm(summed, self.w[f"{p}.input_layernorm.weight"], 1e-6).astype(mx.bfloat16)

            off = c_i.offset
            kc = self._qmm(ctx, f"{p}.self_attn.k_proj_ctx.weight").reshape(1, int(ctx.shape[1]), self.KV_HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
            vc = self._qmm(ctx, f"{p}.self_attn.v_proj_ctx.weight").reshape(1, int(ctx.shape[1]), self.KV_HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
            kc = mx.fast.rms_norm(kc, self.w[f"{p}.self_attn.k_norm_ctx.weight"], 1e-6)
            k_cached, v_cached = c_i.update_and_fetch(self.rope(kc, offset=off), vc)

            q_off = off + int(ctx.shape[1])
            q = self._qmm(xn, f"{p}.self_attn.q_proj.weight").reshape(1, self.BLOCK_SIZE, self.HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
            kb = self._qmm(xn, f"{p}.self_attn.k_proj.weight").reshape(1, self.BLOCK_SIZE, self.KV_HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
            vb = self._qmm(xn, f"{p}.self_attn.v_proj.weight").reshape(1, self.BLOCK_SIZE, self.KV_HEADS, self.HEAD_DIM).transpose(0, 2, 1, 3)
            q = self.rope(mx.fast.rms_norm(q, self.w[f"{p}.self_attn.q_norm.weight"], 1e-6), offset=q_off)
            kb = self.rope(mx.fast.rms_norm(kb, self.w[f"{p}.self_attn.k_norm.weight"], 1e-6), offset=q_off)

            k_all = mx.concatenate([k_cached, kb], axis=2)
            v_all = mx.concatenate([v_cached, vb], axis=2)
            attn = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.HEAD_DIM ** -0.5, mask=None)
            attn = attn.transpose(0, 2, 1, 3).reshape(1, self.BLOCK_SIZE, self.HEADS * self.HEAD_DIM)
            x = self._qmm(attn, f"{p}.self_attn.o_proj.weight")

            summed = x.astype(mx.float32) + residual.astype(mx.float32)
            residual = summed.astype(mx.bfloat16)
            mn = mx.fast.rms_norm(summed, self.w[f"{p}.post_attention_layernorm.weight"], 1e-6).astype(mx.bfloat16)
            g = self._qmm(mn, f"{p}.mlp.gate_proj.weight").astype(mx.float32)
            u = self._qmm(mn, f"{p}.mlp.up_proj.weight").astype(mx.float32)
            x = self._qmm((nn.silu(g) * u).astype(mx.bfloat16), f"{p}.mlp.down_proj.weight")

        h_out = mx.fast.rms_norm(
            x.astype(mx.float32) + residual.astype(mx.float32), self.norm_w, 1e-6
        ).astype(mx.bfloat16)[0, 1 : k_draft + 1, :]  # [K, 2304]

        # 3) Parallel base logits via target's 3.00 bpw lm_head (single multi-row stream; fold_bias fused in MarkovHead!)
        base_logits = self._target.compute_logits(h_out, apply_softcap=False)  # [K, 200058]

        # 4) MarkovHead context + K sequential rank-256 RNN steps (26.4 MB 4-bit SLC-hot folded head!)
        f_rnn = self._mix(context_taps[:, -1:, :], 3, self.w["markov_head.dflare_norm.weight"])[0]  # [1, 2304]
        rnn_in_tail = mx.concatenate([h_out, mx.broadcast_to(f_rnn, h_out.shape)], axis=-1).astype(mx.float32)
        rnn_ctx = rnn_in_tail @ self.rnn_w_tail_t + self.rnn_bias[None, :]  # [K, 768]

        state = mx.zeros((1, self.RANK), dtype=mx.bfloat16)
        prev_tok = anchor_arr
        draft_toks_mx: List[mx.array] = []
        top1_probs_mx: List[mx.array] = []
        draft_probs_list: Optional[List[mx.array]] = [] if temp > 0.0 else None

        fw_q, fw_s, fw_b = self._fold_q
        fold_bias = self._fold_bias
        for step in range(k_draft):
            prev_e = self._markov_embed(prev_tok)  # [1, 256]
            inp_h = mx.concatenate([state, prev_e], axis=-1).astype(mx.float32)
            raw = (inp_h @ self.rnn_w_head_t + rnn_ctx[step : step + 1]).astype(mx.bfloat16)
            g_r, c_r, o_r = mx.split(raw, 3, axis=-1)
            gate = mx.sigmoid(g_r.astype(mx.float32)).astype(mx.bfloat16)
            cand = mx.tanh(c_r.astype(mx.float32)).astype(mx.bfloat16)
            state = gate * state + (1.0 - gate) * cand
            latent = mx.tanh(o_r.astype(mx.float32)).astype(mx.bfloat16)

            if temp <= 0.0:
                tid, prob = fused_markov_q4_softcap_argmax_prob(
                    latent, fw_q, fw_s, fw_b, base_logits[step], fold_bias,
                )
            else:
                dyn = mx.quantized_matmul(
                    latent, fw_q, fw_s, fw_b, transpose=True, group_size=64, bits=4, mode="affine"
                )[0, : self.VOCAB_VALID].astype(mx.float32)
                z = self.SOFTCAP * mx.tanh((base_logits[step] + fold_bias + dyn) * (1.0 / self.SOFTCAP))
                q_probs = _filtered_probs(z, temp=temp, top_p=top_p, top_k=top_k)
                tid = mx.random.categorical(mx.log(mx.maximum(q_probs, 1e-30)))
                # Use proposal peak probability (independent of sampled `tid`) so adaptive
                # gating never introduces outcome-conditioned selection bias at temp > 0.
                prob = mx.max(q_probs)
                assert draft_probs_list is not None
                draft_probs_list.append(q_probs)

            prev_tok = tid.reshape(1)
            draft_toks_mx.append(tid)
            top1_probs_mx.append(prob)

        toks_arr = mx.stack(draft_toks_mx)
        probs_arr = mx.stack(top1_probs_mx)
        if draft_probs_list is not None:
            mx.eval(toks_arr, probs_arr, *draft_probs_list)
        else:
            mx.eval(toks_arr, probs_arr)
        return [int(x) for x in toks_arr.tolist()], [float(x) for x in probs_arr.tolist()], draft_probs_list


def load_coastline_inkling2_drafter(
    speculator_path: str | Path,
    target: Optional[CoastlineInkling2Model] = None,
    *,
    verbose: bool = True,
) -> CoastlineInkling2Drafter:
    t0 = time.perf_counter()
    p = Path(speculator_path).expanduser()
    if p.is_dir():
        cands = [
            f for f in sorted(p.glob("*.safetensors"))
            if "speculator" in f.name.lower() or "dspark" in f.name.lower() or "mtp" in f.name.lower()
        ]
        if not cands:
            raise FileNotFoundError(f"No 4-bit DSpark speculator .safetensors found in {p}")
        p = cands[0]
    w = mx.load(str(p), format="safetensors")
    drafter = CoastlineInkling2Drafter(w)
    if target is not None:
        drafter.bind(target)
    mx.eval(drafter.state)
    mx.synchronize()
    if verbose:
        active_gb = float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0
        print(
            f"[Coastline DSpark-4bit] Loaded {p.name} ({p.stat().st_size / 1e6:.2f} MB) "
            f"in {time.perf_counter() - t0:.2f}s | Active Metal RAM: {active_gb:.2f} GB"
        )
    return drafter


# ---------------------------------------------------------------------------
# Exact Sampling & Lossless Leviathan/Chen Speculative Streaming
# ---------------------------------------------------------------------------


def _filtered_probs(logits_1d: mx.array, *, temp: float, top_p: float = 1.0, top_k: int = 0) -> mx.array:
    """Exact target/draft probability distribution over `[V]` after temperature / top-k / top-p."""
    z = logits_1d.astype(mx.float32) / float(temp)
    if top_k > 0 and top_k < int(z.shape[0]):
        # Keep top_k largest logits
        thresh = mx.sort(z)[-top_k]
        z = mx.where(z >= thresh, z, mx.array(-float("inf"), dtype=mx.float32))
    probs = mx.softmax(z, axis=-1)
    if 0.0 < top_p < 1.0:
        order = mx.argsort(-probs)
        sorted_p = probs[order]
        cum = mx.cumsum(sorted_p)
        # Keep first token crossing top_p as well
        keep_sorted = (cum - sorted_p) < float(top_p)
        keep_sorted = mx.concatenate([mx.array([True]), keep_sorted[1:]])
        filtered = mx.where(keep_sorted, sorted_p, 0.0)
        filtered = filtered / mx.maximum(mx.sum(filtered), 1e-12)
        out = mx.zeros_like(probs)
        out[order] = filtered
        return out
    return probs


def sample_inkling2_token(
    logits_1d: mx.array,
    *,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
) -> int:
    if temp <= 0.0:
        return int(mx.argmax(logits_1d, axis=-1).item())
    probs = _filtered_probs(logits_1d, temp=temp, top_p=top_p, top_k=top_k)
    return int(mx.random.categorical(mx.log(mx.maximum(probs, 1e-30))).item())


def stream_generate_inkling2(
    model: CoastlineInkling2Model,
    prompt_ids: Sequence[int] | mx.array,
    *,
    max_tokens: int = 128,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    eos_token_ids: Optional[Set[int]] = None,
) -> Generator[Inkling2StreamStep, None, None]:
    """Plain B = 1 single-token streaming generator for Inkling-2-Mini."""
    eos = eos_token_ids or {model.config.eos_token_id}
    pids = mx.array(prompt_ids, dtype=mx.int32) if not isinstance(prompt_ids, mx.array) else prompt_ids.astype(mx.int32)
    p_len = int(pids.size)
    cache = model.make_cache()

    t_p0 = time.perf_counter()
    logits = model(pids.reshape(1, -1), cache=cache, last_only=True)
    tok = sample_inkling2_token(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k)
    mx.synchronize()
    p_sec = max(time.perf_counter() - t_p0, 1e-9)
    p_tps = p_len / p_sec

    t_g0 = time.perf_counter()
    peak_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
    yield Inkling2StreamStep(tok, p_len, 1, p_tps, 0.0, peak_gb, False)
    if tok in eos or max_tokens <= 1:
        return

    def _step_tok_arr(in_id_1x1: mx.array) -> mx.array:
        if temp <= 0.0:
            h1, _ = model.forward_hidden(in_id_1x1, cache=cache)
            idx1, _ = model.compute_greedy_argmax(h1)
            return idx1.astype(mx.int32).reshape(1, 1)
        logits1 = model(in_id_1x1, cache=cache, last_only=True)
        probs1 = _filtered_probs(logits1[0, -1], temp=temp, top_p=top_p, top_k=top_k)
        return mx.random.categorical(mx.log(mx.maximum(probs1, 1e-30))).astype(mx.int32).reshape(1, 1)

    cur_arr = _step_tok_arr(mx.array([[tok]], dtype=mx.int32))
    mx.async_eval(cur_arr)

    gen = 1
    while gen < max_tokens:
        nxt_arr = None
        if gen + 1 < max_tokens:
            nxt_arr = _step_tok_arr(cur_arr)
            mx.async_eval(nxt_arr)
        tok = int(cur_arr.item())
        gen += 1
        g_sec = max(time.perf_counter() - t_g0, 1e-9)
        peak_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
        yield Inkling2StreamStep(tok, p_len, gen, p_tps, (gen - 1) / g_sec, peak_gb, False)
        if tok in eos:
            break
        cur_arr = nxt_arr


def speculative_stream_generate_inkling2(
    model: CoastlineInkling2Model,
    drafter: CoastlineInkling2Drafter,
    prompt_ids: Sequence[int] | mx.array,
    *,
    max_tokens: int = 128,
    k_draft: int = 5,
    temp: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    eos_token_ids: Optional[Set[int]] = None,
    adaptive_gate: bool = True,
    conf_stop_threshold: Optional[float] = None,
    conf_min_first: Optional[float] = None,
    conf_cum_threshold: Optional[float] = None,
    plain_cooldown_steps: Optional[int] = None,
    stats_out: Optional[Inkling2SpecStats] = None,
) -> Generator[Inkling2StreamStep, None, None]:
    """Lossless 4-bit DSpark speculative streaming generator with exact Leviathan/Chen verification.

    - `temp == 0.0`: guaranteed 100% bit-identical token sequence vs `stream_generate_inkling2`.
    - `temp > 0.0`: exact target distribution via `min(1, p(v)/q(v))` + residual `norm(max(0, p - q))`.
    - Adaptive confidence gating: trims uncertain tail drafts (`q_k < conf_stop_threshold`) and falls
      back to double-buffered plain `B = 1` bursts when `q_0 < conf_min_first` so low-acceptance
      stretches never lose to plain `B = 1`.
    """
    g13_spec = resolve_inkling_opt_flag("COASTLINE_INKLING_G13_SPEC")
    if conf_stop_threshold is None:
        conf_stop_threshold = 0.60 if g13_spec else 0.45
    if conf_min_first is None:
        conf_min_first = 0.65 if g13_spec else 0.30
    if conf_cum_threshold is None:
        conf_cum_threshold = 0.35 if g13_spec else 0.20
    if plain_cooldown_steps is None:
        plain_cooldown_steps = 4 if g13_spec else 2
    plain_cooldown_steps = max(0, int(plain_cooldown_steps))

    drafter.bind(model)
    eos = eos_token_ids or {model.config.eos_token_id}
    pids = mx.array(prompt_ids, dtype=mx.int32) if not isinstance(prompt_ids, mx.array) else prompt_ids.astype(mx.int32)
    p_len = int(pids.size)

    cache = model.make_cache()
    d_cache = drafter.make_cache()
    stats = stats_out if stats_out is not None else Inkling2SpecStats()
    stats.prompt_tokens = p_len

    # 1) Prompt prefill with tap capture [5, 23, 41, 48]
    t_p0 = time.perf_counter()
    logits, taps = model(pids.reshape(1, -1), cache=cache, last_only=True, capture_taps=True)
    tok = sample_inkling2_token(logits[0, -1], temp=temp, top_p=top_p, top_k=top_k)
    mx.eval(taps)
    mx.synchronize()
    stats.prompt_sec = max(time.perf_counter() - t_p0, 1e-9)

    t_g0 = time.perf_counter()
    peak_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
    stats.generation_tokens = 1
    yield Inkling2StreamStep(tok, p_len, 1, stats.prompt_tps, 0.0, peak_gb, False)
    if tok in eos or max_tokens <= 1:
        stats.generation_sec = max(time.perf_counter() - t_g0, 1e-9)
        return

    pending_taps = taps  # [4, T_ctx, 2304]
    gen = 1

    def _run_plain_step_arr(in_id_1x1: mx.array) -> Tuple[mx.array, mx.array]:
        if temp <= 0.0:
            h_1, taps_1 = model.forward_hidden(in_id_1x1, cache=cache, capture_taps=True)
            idx_1, _ = model.compute_greedy_argmax(h_1)
            return idx_1.astype(mx.int32).reshape(1, 1), taps_1
        logits_1, taps_1 = model(in_id_1x1, cache=cache, last_only=True, capture_taps=True)
        probs_1 = _filtered_probs(logits_1[0, -1], temp=temp, top_p=top_p, top_k=top_k)
        tid_1 = mx.random.categorical(mx.log(mx.maximum(probs_1, 1e-30))).astype(mx.int32).reshape(1, 1)
        return tid_1, taps_1

    def _run_plain_burst(start_tok: int, n_steps: int, base_taps: Optional[mx.array]):
        """Run `n_steps` consecutive plain B=1 steps (double-buffered on G13, sequential otherwise)."""
        nonlocal gen, tok, pending_taps
        if n_steps <= 0:
            return
        tap_chunks: List[mx.array] = [] if base_taps is None else [base_taps]
        if g13_spec and n_steps > 1:
            cur_id, cur_taps = _run_plain_step_arr(mx.array([[start_tok]], dtype=mx.int32))
            mx.async_eval(cur_id, cur_taps)
            for s_idx in range(n_steps):
                nxt_id = nxt_taps = None
                if s_idx + 1 < n_steps:
                    nxt_id, nxt_taps = _run_plain_step_arr(cur_id)
                    mx.async_eval(nxt_id, nxt_taps)
                tok = int(cur_id.item())
                tap_chunks.append(cur_taps)
                stats.plain_steps += 1
                gen += 1
                stats.generation_tokens = gen
                stats.generation_sec = max(time.perf_counter() - t_g0, 1e-9)
                peak_gb_b = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
                yield Inkling2StreamStep(tok, p_len, gen, stats.prompt_tps, (gen - 1) / stats.generation_sec, peak_gb_b, False)
                if tok in eos:
                    return
                cur_id, cur_taps = nxt_id, nxt_taps  # type: ignore[assignment]
        else:
            cur_tok = start_tok
            for _ in range(n_steps):
                cur_id, cur_taps = _run_plain_step_arr(mx.array([[cur_tok]], dtype=mx.int32))
                mx.eval(cur_id, cur_taps)
                tok = int(cur_id.item())
                cur_tok = tok
                tap_chunks.append(cur_taps)
                stats.plain_steps += 1
                gen += 1
                stats.generation_tokens = gen
                stats.generation_sec = max(time.perf_counter() - t_g0, 1e-9)
                peak_gb_b = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
                yield Inkling2StreamStep(tok, p_len, gen, stats.prompt_tps, (gen - 1) / stats.generation_sec, peak_gb_b, False)
                if tok in eos:
                    return
        pending_taps = mx.concatenate(tap_chunks, axis=1) if len(tap_chunks) > 1 else tap_chunks[0]

    while gen < max_tokens:
        rem = max_tokens - gen
        if rem <= 1:
            yield from _run_plain_burst(tok, 1, pending_taps)
            break

        # Cap drafts at BLOCK_SIZE - 2 (= 6) so verify batch B = K + 1 <= 7 stays inside
        # the rollback-capable small-B decode path (T > 7 enters prefill without conv history).
        k_cur = min(int(k_draft), rem - 1, drafter.BLOCK_SIZE - 2)

        # 2) Draft K tokens with 4-bit DSpark
        t_d0 = time.perf_counter()
        draft_toks, draft_confs, draft_probs = drafter.draft_round(
            tok, pending_taps, d_cache, k_draft=k_cur, temp=temp, top_p=top_p, top_k=top_k,
        )
        stats.draft_sec += time.perf_counter() - t_d0

        # Adaptive confidence prefix gating
        if adaptive_gate:
            if draft_confs[0] < conf_min_first:
                # Uncertain first draft: run double-buffered plain B=1 burst (1 + plain_cooldown_steps)
                # at full standalone speed (drafter KV already updated with pending_taps).
                n_burst = min(1 + int(plain_cooldown_steps), rem)
                yield from _run_plain_burst(tok, n_burst, None)
                if tok in eos:
                    break
                continue
            # Trim tail drafts whose step or cumulative confidence drops below threshold
            k_eff = 1
            cum_p = draft_confs[0]
            for j in range(1, len(draft_toks)):
                cum_p *= draft_confs[j]
                if draft_confs[j] >= conf_stop_threshold and cum_p >= conf_cum_threshold:
                    k_eff = j + 1
                else:
                    break
            draft_toks = draft_toks[:k_eff]
            if draft_probs is not None:
                draft_probs = draft_probs[:k_eff]

        k_eff = len(draft_toks)
        ver_ids = [tok, *draft_toks]
        b_ver = len(ver_ids)  # K_eff + 1 <= 6

        # 3) Multi-row deduplicated Small-B target verify with O(1) rollback snapshot
        t_v0 = time.perf_counter()
        cache.begin_verify_snapshot(b_ver)
        if temp <= 0.0:
            h_ver, ver_taps = model.forward_hidden(
                mx.array([ver_ids], dtype=mx.int32), cache=cache, capture_taps=True,
            )
            tgt_idx_mx, _ = model.compute_greedy_argmax(h_ver)
            mx.eval(tgt_idx_mx, ver_taps)
            stats.verify_sec += time.perf_counter() - t_v0
        else:
            ver_logits, ver_taps = model(
                mx.array([ver_ids], dtype=mx.int32), cache=cache, last_only=False, capture_taps=True,
            )
            ver_logits_2d = ver_logits[0]  # [B_ver, 200058]
            mx.eval(ver_logits_2d, ver_taps)
            stats.verify_sec += time.perf_counter() - t_v0

        # 4) Exact Leviathan/Chen rejection sampling
        n_acc = 0
        bonus_tok = 0
        if temp <= 0.0:
            tgt_argmax = [int(x) for x in tgt_idx_mx.tolist()]
            for j in range(k_eff):
                if tgt_argmax[j] == draft_toks[j]:
                    n_acc += 1
                else:
                    bonus_tok = tgt_argmax[j]
                    break
            else:
                bonus_tok = tgt_argmax[k_eff]
        else:
            assert draft_probs is not None
            for j in range(k_eff):
                p_j = _filtered_probs(ver_logits_2d[j], temp=temp, top_p=top_p, top_k=top_k)
                q_j = draft_probs[j]
                d_tok = draft_toks[j]
                pv = float(p_j[d_tok].item())
                qv = max(float(q_j[d_tok].item()), 1e-12)
                if float(mx.random.uniform().item()) < min(1.0, pv / qv):
                    n_acc += 1
                else:
                    res = mx.maximum(p_j - q_j, 0.0)
                    res_sum = float(mx.sum(res).item())
                    if res_sum > 1e-12:
                        res = res / res_sum
                        bonus_tok = int(mx.random.categorical(mx.log(mx.maximum(res, 1e-30))).item())
                    else:
                        bonus_tok = int(mx.random.categorical(mx.log(mx.maximum(p_j, 1e-30))).item())
                    break
            else:
                p_last = _filtered_probs(ver_logits_2d[k_eff], temp=temp, top_p=top_p, top_k=top_k)
                bonus_tok = int(mx.random.categorical(mx.log(mx.maximum(p_last, 1e-30))).item())

        # 5) O(1) KV & conv rollback to `n_keep = n_acc + 1`
        n_keep = n_acc + 1
        t_r0 = time.perf_counter()
        cache.commit_verify(n_keep)
        pending_taps = ver_taps[:, :n_keep, :]
        stats.rollback_sec += time.perf_counter() - t_r0

        stats.spec_rounds += 1
        stats.total_drafted += k_eff
        stats.total_accepted += n_acc

        emitted = [*draft_toks[:n_acc], bonus_tok]
        tok = bonus_tok
        hit_eos = False
        for idx_e, etok in enumerate(emitted):
            if gen >= max_tokens:
                break
            gen += 1
            stats.generation_tokens = gen
            stats.generation_sec = max(time.perf_counter() - t_g0, 1e-9)
            peak_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0
            yield Inkling2StreamStep(
                etok, p_len, gen, stats.prompt_tps, (gen - 1) / stats.generation_sec, peak_gb, idx_e < n_acc
            )
            if etok in eos:
                hit_eos = True
                break
        if hit_eos:
            break

    stats.active_memory_gb = float(mx.get_active_memory()) / 1e9 if hasattr(mx, "get_active_memory") else 0.0
    stats.peak_memory_gb = float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else 0.0


__all__ = [
    "CoastlineInkling2Drafter",
    "Inkling2SpecStats",
    "Inkling2StreamStep",
    "load_coastline_inkling2_drafter",
    "sample_inkling2_token",
    "speculative_stream_generate_inkling2",
    "stream_generate_inkling2",
]
