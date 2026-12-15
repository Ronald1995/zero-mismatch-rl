"""Ascend 950DT Canonical-Forward / Native-BF16-Backward GRPO LoRA Trainer for DeepSeek-V4.1-Flash-1017.

Implements strict train-inference bitwise alignment (`new_lp_before_step == rollout_lp`,
`bit_diffs == 0`, `ratio == 1.0`) directly inside the differentiable GRPO training pass:

  - Forward pass (`_CanonicalLayerAutograd` + `_CanonicalHeadLogprobAutograd`):
    Executes the exact same ragged-batched Scheme-1 canonical XArch forward as H20 `vLLM`
    and Ascend 950DT `vLLM-Ascend` (3-slice Ozaki-I INT8->INT32 GEMM, 0-SFU nonlinear
    primitives, vectorized `sparse_attn_xarch`, packed `lm_head`, `log_softmax_xarch`)
    over trainable layers `35..39` using live `self.lora_params`, starting from the exact
    Layer-34 activation & shared state captured during `vLLM-Ascend` forward.
  - Backward pass:
    Uses chunked analytical softmax + `lm_head` backward followed by per-trajectory
    recomputed native-BF16 autograd backward (`_FrozenFP4Linear` / `_FrozenFP8Linear`,
    zero extra HBM copies) into FP32 master LoRA parameters, followed by FP32 AdamW.

Trainable adapters (20 LoRA pairs = 616,960 params, r=4, alpha=16, scale=4.0):
  - layers.{35..39}.wq_a : (5120 -> 1280)
  - layers.{35..39}.wkv  : (5120 -> 512)
  - layers.{35..39}.wo_b : (8192 -> 5120)
  - layers.{35..39}.gate : (5120 -> 384)
"""

from __future__ import annotations

import hashlib
import math
import struct
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

import dsv41_xarch_ops as xo
from dsv41_xarch_model import (
    LORA_ALPHA,
    LORA_LAYERS,
    LORA_RANK,
    LORA_SCALE,
    LORA_TARGETS,
    XArchDeepSeekV41Model,
    XArchLayer,
)


def _f32_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _rmsnorm_diff(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    rsqrt = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (w.float() * (xf * rsqrt)).to(x.dtype)


def _rope_diff(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    # Adjacent-pair complex rotation matching ref_inference/model.py
    # x: [B, S, D] or [B, S, H, D]; cos/sin: [S, D//2]
    orig = x.dtype
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    if x0.ndim == 4:
        c = cos[None, :, None, :]
        s = sin[None, :, None, :]
    elif x0.ndim == 3:
        c = cos[None, :, :]
        s = sin[None, :, :]
    else:
        c, s = cos, sin
    if inverse:
        y0 = x0 * c + x1 * s
        y1 = x1 * c - x0 * s
    else:
        y0 = x0 * c - x1 * s
        y1 = x1 * c + x0 * s
    return torch.stack([y0, y1], dim=-1).flatten(-2).to(orig)


def _hc_mixes_diff(layer: XArchLayer, x: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = x.flatten(2).float()
    rsqrt = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + layer.norm_eps)
    mixes = F.linear(xf, layer.w[f"hc_{kind}_fn"]) * rsqrt
    hc = layer.hc_mult
    scale = layer.w[f"hc_{kind}_scale"]
    base = layer.w[f"hc_{kind}_base"]
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc])
    post = 2.0 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb_raw = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = torch.exp(comb_raw - comb_raw.amax(dim=-1, keepdim=True))
    eps = layer.hc_eps
    for _ in range(layer.hc_sinkhorn_iters):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


class _FrozenFP8Linear(torch.autograd.Function):
    """Differentiable in x, saves 0 extra HBM bytes (keeps reference to compact uint8 FP8 weight + UE8M0 scale)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_u8: torch.Tensor, s_u8: torch.Tensor, block_size: int) -> torch.Tensor:
        ctx.save_for_backward(w_u8, s_u8)
        ctx.block_size = block_size
        w_bf16 = xo.dequant_fp8_e4m3_ue8m0_to_bf16(w_u8, s_u8, block_size)
        return F.linear(x, w_bf16)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_u8, s_u8 = ctx.saved_tensors
        w_bf16 = xo.dequant_fp8_e4m3_ue8m0_to_bf16(w_u8, s_u8, ctx.block_size)
        grad_x = torch.matmul(grad_out.to(torch.bfloat16), w_bf16)
        return grad_x.to(grad_out.dtype), None, None, None


class _FrozenFP4Linear(torch.autograd.Function):
    """Differentiable in x, saves 0 extra HBM bytes (keeps reference to compact uint8 FP4 weight + UE8M0 scale)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w_u8, s_u8)
        w_bf16 = xo.dequant_fp4_e2m1_ue8m0_to_bf16(w_u8, s_u8, 32)
        return F.linear(x, w_bf16)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_u8, s_u8 = ctx.saved_tensors
        w_bf16 = xo.dequant_fp4_e2m1_ue8m0_to_bf16(w_u8, s_u8, 32)
        grad_x = torch.matmul(grad_out.to(torch.bfloat16), w_bf16)
        return grad_x.to(grad_out.dtype), None, None


def _fp8_linear(x: torch.Tensor, qlin) -> torch.Tensor:
    return _FrozenFP8Linear.apply(x, qlin.w_u8, qlin.s_u8, qlin.block_size)


def _fp4_linear(x: torch.Tensor, w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    return _FrozenFP4Linear.apply(x, w_u8, s_u8)


def _dequant_fp8_nograd(qlin) -> torch.Tensor:
    with torch.no_grad():
        return xo.dequant_fp8_e4m3_ue8m0_to_bf16(qlin.w_u8, qlin.s_u8, qlin.block_size)


def _sync_live_lora_to_layer(layer: XArchLayer, lora_8: tuple[torch.Tensor, ...]) -> None:
    """Sync live FP32 LoRA parameters into layer.lora via CPU BF16 cast (matching safetensors export bit-for-bit)."""
    for idx_t, name in enumerate(LORA_TARGETS):
        a_bf16 = lora_8[2 * idx_t].detach().cpu().to(torch.bfloat16).contiguous().to(layer.device)
        b_bf16 = lora_8[2 * idx_t + 1].detach().cpu().to(torch.bfloat16).contiguous().to(layer.device)
        if int(torch.count_nonzero(b_bf16).item()) == 0:
            layer.lora.pop(name, None)
        else:
            layer.lora[name] = (a_bf16, b_bf16)


class _CanonicalLayerAutograd(torch.autograd.Function):
    """Exact ragged-batched canonical XArch forward + per-trajectory recomputed native-BF16 backward."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        wq_a_A: torch.Tensor,
        wq_a_B: torch.Tensor,
        wkv_A: torch.Tensor,
        wkv_B: torch.Tensor,
        wo_b_A: torch.Tensor,
        wo_b_B: torch.Tensor,
        gate_A: torch.Tensor,
        gate_B: torch.Tensor,
        trainer: DSV41TopLayersGRPOTrainer,
        layer: XArchLayer,
        all_pos: torch.Tensor,
        spans: list[tuple[int, int, int]],
        req_shareds_in: list[dict[str, Any]],
        shared_out_box: list[Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lora_8 = (wq_a_A, wq_a_B, wkv_A, wkv_B, wo_b_A, wo_b_B, gate_A, gate_B)
        req_shareds_out = [dict(sr) for sr in req_shareds_in]
        req_l_states = [{} for _ in spans]
        with torch.no_grad():
            _sync_live_lora_to_layer(layer, lora_8)
            h_out, pre_mix_out = layer.forward_batch(
                h,
                pre_mix,
                all_pos,
                spans,
                req_l_states,
                req_shareds_out,
                engram_emb_bf16=None,
            )
        shared_out_box[0] = req_shareds_out
        ctx.save_for_backward(h, pre_mix, *lora_8)
        ctx.trainer = trainer
        ctx.layer = layer
        ctx.spans = spans
        ctx.req_shareds_out = req_shareds_out
        return h_out, pre_mix_out

    @staticmethod
    def backward(ctx, grad_h_out: torch.Tensor, grad_pre_mix_out: torch.Tensor):
        saved = ctx.saved_tensors
        h, pre_mix = saved[0], saved[1]
        lora_8 = saved[2:]
        trainer: DSV41TopLayersGRPOTrainer = ctx.trainer
        layer: XArchLayer = ctx.layer
        spans: list[tuple[int, int, int]] = ctx.spans
        req_shareds_out: list[dict[str, Any]] = ctx.req_shareds_out

        needs_h = ctx.needs_input_grad[0]
        needs_pm = ctx.needs_input_grad[1]
        grad_h_in = torch.zeros_like(h) if needs_h else None
        grad_pm_in = torch.zeros_like(pre_mix) if needs_pm else None
        grad_lora = [torch.zeros_like(p) for p in lora_8]

        # Recompute differentiable BF16 Jacobian one trajectory at a time to keep peak HBM minimal
        for r, (qs, qe, _sp) in enumerate(spans):
            h_r = h[:, qs:qe].detach().requires_grad_(needs_h)
            pm_r = pre_mix[:, qs:qe].detach().requires_grad_(needs_pm)
            lora_r = [p.detach().requires_grad_(True) for p in lora_8]

            with torch.enable_grad():
                h_d, pm_d = trainer._forward_layer_diff_with_lora(
                    layer, h_r, pm_r, req_shareds_out[r], lora_r
                )

            inputs_to_grad: list[torch.Tensor] = []
            if needs_h:
                inputs_to_grad.append(h_r)
            if needs_pm:
                inputs_to_grad.append(pm_r)
            inputs_to_grad.extend(lora_r)

            g_h_slice = (
                grad_h_out[:, qs:qe].to(h_d.dtype)
                if grad_h_out is not None
                else torch.zeros_like(h_d)
            )
            g_pm_slice = (
                grad_pre_mix_out[:, qs:qe].to(pm_d.dtype)
                if grad_pre_mix_out is not None
                else torch.zeros_like(pm_d)
            )
            grads = torch.autograd.grad(
                outputs=(h_d, pm_d),
                inputs=inputs_to_grad,
                grad_outputs=(g_h_slice, g_pm_slice),
                allow_unused=True,
            )

            cursor = 0
            if needs_h:
                gh = grads[cursor]
                cursor += 1
                if gh is not None:
                    grad_h_in[:, qs:qe] = gh.to(grad_h_in.dtype)
            if needs_pm:
                gpm = grads[cursor]
                cursor += 1
                if gpm is not None:
                    grad_pm_in[:, qs:qe] = gpm.to(grad_pm_in.dtype)
            for k in range(len(lora_8)):
                gl = grads[cursor + k]
                if gl is not None:
                    grad_lora[k].add_(gl.to(grad_lora[k].dtype))

        return (
            grad_h_in,
            grad_pm_in,
            *grad_lora,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _CanonicalHeadLogprobAutograd(torch.autograd.Function):
    """Exact canonical final_norm + lm_head + log_softmax_xarch forward + low-HBM chunked backward."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        model: XArchDeepSeekV41Model,
        gen_pos_indices: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            h_final = XArchLayer._hc_pre(h, pre_mix)
            h_norm = xo.rmsnorm_xarch(h_final, model.final_norm_weight, model.norm_eps)
            h_gen = h_norm[0].index_select(0, gen_pos_indices)
            logits = xo.ozaki_matmul_packed(h_gen, model.head_packed, out_dtype=torch.float32)
            log_probs = xo.log_softmax_xarch(logits)
            chosen_lp = log_probs.gather(1, target_ids.unsqueeze(-1)).squeeze(-1)
        ctx.save_for_backward(h, pre_mix, gen_pos_indices, target_ids)
        ctx.model = model
        return chosen_lp

    @staticmethod
    def backward(ctx, grad_chosen_lp: torch.Tensor):
        h, pre_mix, gen_pos_indices, target_ids = ctx.saved_tensors
        model: XArchDeepSeekV41Model = ctx.model
        needs_h = ctx.needs_input_grad[0]
        needs_pm = ctx.needs_input_grad[1]
        if not (needs_h or needs_pm):
            return None, None, None, None, None

        # Step 1: Analytical chunked backward through log_softmax + lm_head (peak logits < 70 MB)
        with torch.no_grad():
            h_final_ng = XArchLayer._hc_pre(h, pre_mix)
            h_norm_ng = xo.rmsnorm_xarch(h_final_ng, model.final_norm_weight, model.norm_eps)
            h_gen_ng = h_norm_ng[0].index_select(0, gen_pos_indices)
            n_gen = int(h_gen_ng.shape[0])
            grad_h_gen = torch.empty_like(h_gen_ng)
            chunk = 128
            for c0 in range(0, n_gen, chunk):
                c1 = min(n_gen, c0 + chunk)
                logits_c = F.linear(h_gen_ng[c0:c1], model.head_weight).float()
                probs_c = torch.softmax(logits_c, dim=-1)
                g_c = grad_chosen_lp[c0:c1].float()
                d_logits_c = -g_c.unsqueeze(-1) * probs_c
                d_logits_c.scatter_add_(1, target_ids[c0:c1].unsqueeze(-1), g_c.unsqueeze(-1))
                grad_h_gen[c0:c1] = torch.matmul(d_logits_c.to(torch.bfloat16), model.head_weight)

        # Step 2: Autograd backward through final RMSNorm + HC pre-mix at gen_pos_indices
        h_sel = h[0].index_select(0, gen_pos_indices).detach().requires_grad_(needs_h)
        pm_sel = pre_mix[0].index_select(0, gen_pos_indices).detach().requires_grad_(needs_pm)
        with torch.enable_grad():
            h_final_d = (pm_sel.unsqueeze(-1) * h_sel.float()).sum(dim=1).to(torch.bfloat16)
            h_norm_d = _rmsnorm_diff(h_final_d, model.final_norm_weight, model.norm_eps)

        inputs = []
        if needs_h:
            inputs.append(h_sel)
        if needs_pm:
            inputs.append(pm_sel)
        grads = torch.autograd.grad(
            outputs=(h_norm_d,),
            inputs=inputs,
            grad_outputs=(grad_h_gen,),
            allow_unused=True,
        )

        cursor = 0
        grad_h = None
        grad_pm = None
        if needs_h:
            grad_h = torch.zeros_like(h)
            gh_sel = grads[cursor]
            cursor += 1
            if gh_sel is not None:
                grad_h[0].index_add_(0, gen_pos_indices, gh_sel.to(grad_h.dtype))
        if needs_pm:
            grad_pm = torch.zeros_like(pre_mix)
            gpm_sel = grads[cursor]
            if gpm_sel is not None:
                grad_pm[0].index_add_(0, gen_pos_indices, gpm_sel.to(grad_pm.dtype))

        return grad_h, grad_pm, None, None, None


class DSV41TopLayersGRPOTrainer:
    """Canonical-Forward / Native-BF16-Backward GRPO LoRA Trainer over layers 35..39 + norm + head on Ascend 950DT."""

    def __init__(
        self,
        xarch_model: XArchDeepSeekV41Model,
        lr: float = 1.5e-4,
        clip_eps: float = 0.2,
        grad_clip: float = 0.5,
        seed: int = 42,
        train_micro_batch: int = 8,
    ) -> None:
        self.model = xarch_model
        self.clip_eps = clip_eps
        self.grad_clip = grad_clip
        self.train_micro_batch = max(1, int(train_micro_batch))

        # Build FP32 master LoRA parameters on the exact device owning each layer (35..39)
        self.lora_params = nn.ParameterDict()
        g = torch.Generator(device="cpu").manual_seed(seed)
        dims = {
            "wq_a": (1280, 5120),
            "wkv": (512, 5120),
            "wo_b": (5120, 8192),
            "gate": (384, 5120),
        }
        for lid in LORA_LAYERS:
            dev = self.model.layers[lid].device
            for name in LORA_TARGETS:
                out_d, in_d = dims[name]
                # Standard Kaiming init for A, exact zero for B -> Step 0 matches base model identically
                a_init = torch.empty((LORA_RANK, in_d), dtype=torch.float32)
                nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=g)
                b_init = torch.zeros((out_d, LORA_RANK), dtype=torch.float32)
                self.lora_params[f"l{lid}_{name}_A"] = nn.Parameter(a_init.to(dev))
                self.lora_params[f"l{lid}_{name}_B"] = nn.Parameter(b_init.to(dev))

        self.optimizer = torch.optim.AdamW(
            list(self.lora_params.parameters()),
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
        )
        n_params = sum(p.numel() for p in self.lora_params.parameters())
        print(
            f"[950-GRPO-Trainer] Initialized {len(self.lora_params)//2} LoRA pairs ({n_params:,} params) "
            f"on layers {LORA_LAYERS[0]}..{LORA_LAYERS[-1]} | mode=canonical-forward+native-bf16-backward "
            f"| train_mb={self.train_micro_batch}",
            flush=True,
        )

    @staticmethod
    def _lora_delta_from_pair(a_p: torch.Tensor, b_p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        a = a_p.to(x.dtype)
        b = b_p.to(x.dtype)
        return F.linear(F.linear(x, a), b).float() * LORA_SCALE

    def _forward_layer_diff_with_lora(
        self,
        layer: XArchLayer,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        shared: dict[str, Any],
        lora_8: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-trajectory differentiable native-BF16 layer forward used during backward recomputation."""
        dev = layer.device
        bsz, seqlen = h.shape[0], h.shape[1]
        rd = layer.rope_head_dim
        pos = torch.arange(seqlen, device=dev)
        cos_q, sin_q = layer.rope_cos[pos], layer.rope_sin[pos]
        wq_a_A, wq_a_B, wkv_A, wkv_B, wo_b_A, wo_b_B, gate_A, gate_B = lora_8

        # --- Attention block ---
        residual = h
        attn_pre, attn_post, attn_comb = _hc_mixes_diff(layer, h, "attn")
        x = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        x = _rmsnorm_diff(x, layer.w["attn_norm"], layer.norm_eps)

        qr_lin = (_fp8_linear(x, layer.w["attn.wq_a"]).float() + self._lora_delta_from_pair(wq_a_A, wq_a_B, x)).to(
            torch.bfloat16
        )
        qr = _rmsnorm_diff(qr_lin, layer.w["attn.q_norm"], layer.norm_eps)
        q = _fp8_linear(qr, layer.w["attn.wq_b"]).unflatten(-1, (layer.n_heads, layer.head_dim))
        q = torch.cat([q[..., :-rd], _rope_diff(q[..., -rd:], cos_q, sin_q, False)], dim=-1)

        kv_lin = (_fp8_linear(x, layer.w["attn.wkv"]).float() + self._lora_delta_from_pair(wkv_A, wkv_B, x)).to(
            torch.bfloat16
        )
        kv = _rmsnorm_diff(kv_lin, layer.w["attn.kv_norm"], layer.norm_eps)
        kv = torch.cat([kv[..., :-rd], _rope_diff(kv[..., -rd:], cos_q, sin_q, False)], dim=-1)

        comp_kv = shared["compress_kv"].contiguous().to(dev)
        kv_cat = torch.cat([kv, comp_kv], dim=1)
        comp_len = int(comp_kv.shape[1])

        q_h = q.transpose(1, 2).float()
        k_t = kv_cat.float().transpose(1, 2)
        scores = torch.matmul(q_h, k_t.unsqueeze(1)) * layer.softmax_scale

        # Exact visibility mask: sliding window + compressed indices (supports both S <= 512 and S > 512)
        ti = torch.arange(seqlen, device=dev).unsqueeze(1)
        kj_w = torch.arange(seqlen, device=dev).unsqueeze(0)
        win_mask = (kj_w <= ti) & (kj_w >= (ti - layer.window_size + 1))

        topk_raw = shared.get("topk_idxs_raw")
        if topk_raw is not None and comp_len > layer.index_topk:
            comp_mask = torch.zeros((seqlen, comp_len), dtype=torch.bool, device=dev)
            idx_r = topk_raw[0].to(dev).to(torch.int64)
            valid = idx_r >= 0
            safe_idx = torch.where(valid, idx_r, torch.zeros_like(idx_r))
            comp_mask.scatter_(1, safe_idx, valid)
        else:
            kj_c = torch.arange(comp_len, device=dev).unsqueeze(0)
            comp_mask = kj_c <= ti

        full_mask = torch.cat([win_mask, comp_mask], dim=1)
        scores = scores.masked_fill(~full_mask[None, None, :, :], -1e9)

        sink = layer.w["attn.attn_sink"].view(1, layer.n_heads, 1, 1).expand(bsz, layer.n_heads, seqlen, 1)
        scores_aug = torch.cat([scores, sink], dim=-1)
        probs = torch.softmax(scores_aug, dim=-1)[..., :-1]
        o = torch.matmul(probs, kv_cat.float().unsqueeze(1)).transpose(1, 2).to(torch.bfloat16)
        o = torch.cat([o[..., :-rd], _rope_diff(o[..., -rd:], cos_q, sin_q, True)], dim=-1)

        wo_a = _dequant_fp8_nograd(layer.w["attn.wo_a"]).view(layer.o_groups, layer.o_lora_rank, -1)
        o_grp = o.reshape(bsz, seqlen, layer.o_groups, -1)
        o_flat = torch.cat([F.linear(o_grp[:, :, g, :], wo_a[g]) for g in range(layer.o_groups)], dim=-1)
        attn_out = (_fp8_linear(o_flat, layer.w["attn.wo_b"]).float() + self._lora_delta_from_pair(wo_b_A, wo_b_B, o_flat)).to(
            torch.bfloat16
        )
        h = (
            attn_post.unsqueeze(-1) * attn_out.float().unsqueeze(-2)
            + (attn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=2)
        ).to(torch.bfloat16)

        # --- MoE FFN block ---
        residual = h
        ffn_pre, ffn_post, ffn_comb = _hc_mixes_diff(layer, h, "ffn")
        x = (attn_pre.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        x = _rmsnorm_diff(x, layer.w["ffn_norm"], layer.norm_eps)
        x_flat = x.reshape(-1, layer.dim)

        g_logits = F.linear(x_flat, layer.w["ffn.gate.weight"]).float() + self._lora_delta_from_pair(gate_A, gate_B, x_flat)
        scores_g = torch.sqrt(F.softplus(g_logits).clamp_min(1e-20))
        with torch.no_grad():
            indices = (scores_g + layer.w["ffn.gate.bias"]).topk(layer.topk, dim=-1).indices
        weights = scores_g.gather(1, indices)
        weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * layer.route_scale

        routed_sum = torch.zeros_like(x_flat, dtype=torch.float32)
        idx_np = indices.detach().cpu().numpy()
        groups: dict[int, tuple[list[int], list[int]]] = {}
        for t_i in range(idx_np.shape[0]):
            row = idx_np[t_i]
            for s_i in range(layer.topk):
                eid = int(row[s_i])
                g = groups.get(eid)
                if g is None:
                    groups[eid] = ([t_i], [s_i])
                else:
                    g[0].append(t_i)
                    g[1].append(s_i)
        for eid in sorted(groups.keys()):
            t_list, s_list = groups[eid]
            tok_idx = torch.tensor(t_list, dtype=torch.int64, device=dev)
            slot_idx = torch.tensor(s_list, dtype=torch.int64, device=dev)
            xt = x_flat.index_select(0, tok_idx)
            gate_e = _fp4_linear(xt, layer.exp_w1_u8[eid], layer.exp_w1_s[eid]).float().clamp(max=layer.swiglu_limit)
            up_e = _fp4_linear(xt, layer.exp_w3_u8[eid], layer.exp_w3_s[eid]).float().clamp(
                min=-layer.swiglu_limit, max=layer.swiglu_limit
            )
            act_e = (F.silu(gate_e) * up_e) * weights[tok_idx, slot_idx].unsqueeze(-1)
            e_out = _fp4_linear(act_e.to(torch.bfloat16), layer.exp_w2_u8[eid], layer.exp_w2_s[eid]).float()
            routed_sum = routed_sum.index_add(0, tok_idx, e_out)

        sg = _fp8_linear(x_flat, layer.w["ffn.shared.w1"]).float().clamp(max=layer.swiglu_limit)
        su = _fp8_linear(x_flat, layer.w["ffn.shared.w3"]).float().clamp(min=-layer.swiglu_limit, max=layer.swiglu_limit)
        shared_out = _fp8_linear((F.silu(sg) * su).to(torch.bfloat16), layer.w["ffn.shared.w2"]).float()

        moe_out = (routed_sum + shared_out).to(torch.bfloat16).reshape(x.shape)
        h = (
            ffn_post.unsqueeze(-1) * moe_out.float().unsqueeze(-2)
            + (ffn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=2)
        ).to(torch.bfloat16)
        return h, ffn_pre

    def _forward_microbatch_canonical_logprobs(
        self,
        mb_trajs: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Differentiable canonical forward for a micro-batch of trajectories -> packed completion logprobs [N_gen] FP32."""
        dev_first = self.model.layers[LORA_LAYERS[0]].device

        h_parts: list[torch.Tensor] = []
        pm_parts: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []
        spans: list[tuple[int, int, int]] = []
        req_shareds: list[dict[str, Any]] = []
        gen_pos_list: list[int] = []
        target_id_list: list[int] = []
        traj_gen_slices: list[tuple[int, int]] = []

        cur = 0
        g_cur = 0
        for tr in mb_trajs:
            cs = tr["cached_state"]
            h_r = cs["h"].detach().clone().to(dev_first)
            pm_r = cs["pre_mix"].detach().clone().to(dev_first)
            seqlen = int(h_r.shape[1])
            p_len = len(tr["prompt_token_ids"])
            gen_ids = list(tr["gen_token_ids"])
            g_len = len(gen_ids)
            assert seqlen == p_len + g_len, f"Cached seqlen={seqlen} != prompt({p_len})+gen({g_len})"

            h_parts.append(h_r)
            pm_parts.append(pm_r)
            pos_parts.append(torch.arange(0, seqlen, dtype=torch.int64, device=dev_first))
            spans.append((cur, cur + seqlen, 0))

            sr: dict[str, Any] = {}
            for k in ("compress_kv", "topk_idxs_raw", "index_k", "candidates"):
                v = cs.get(k)
                if v is not None:
                    sr[k] = v.detach().clone().to(dev_first)
            req_shareds.append(sr)

            for k in range(g_len):
                gen_pos_list.append(cur + p_len - 1 + k)
                target_id_list.append(int(gen_ids[k]))
            traj_gen_slices.append((g_cur, g_cur + g_len))
            cur += seqlen
            g_cur += g_len

        h = torch.cat(h_parts, dim=1)
        pre_mix = torch.cat(pm_parts, dim=1)
        all_pos = torch.cat(pos_parts, dim=0)

        for lid in LORA_LAYERS:
            layer = self.model.layers[lid]
            if h.device != layer.device:
                h = h.contiguous().to(layer.device)
                pre_mix = pre_mix.contiguous().to(layer.device)
                all_pos = all_pos.to(layer.device)
            lora_8 = (
                self.lora_params[f"l{lid}_wq_a_A"],
                self.lora_params[f"l{lid}_wq_a_B"],
                self.lora_params[f"l{lid}_wkv_A"],
                self.lora_params[f"l{lid}_wkv_B"],
                self.lora_params[f"l{lid}_wo_b_A"],
                self.lora_params[f"l{lid}_wo_b_B"],
                self.lora_params[f"l{lid}_gate_A"],
                self.lora_params[f"l{lid}_gate_B"],
            )
            shared_out_box: list[Any] = [None]
            h, pre_mix = _CanonicalLayerAutograd.apply(
                h,
                pre_mix,
                *lora_8,
                self,
                layer,
                all_pos,
                spans,
                req_shareds,
                shared_out_box,
            )
            req_shareds = shared_out_box[0]

        dev_last = self.model.devices[-1]
        if h.device != dev_last:
            h = h.contiguous().to(dev_last)
            pre_mix = pre_mix.contiguous().to(dev_last)
        gen_pos_t = torch.tensor(gen_pos_list, dtype=torch.int64, device=dev_last)
        target_t = torch.tensor(target_id_list, dtype=torch.int64, device=dev_last)
        chosen_lp = _CanonicalHeadLogprobAutograd.apply(h, pre_mix, self.model, gen_pos_t, target_t)
        return chosen_lp, traj_gen_slices

    def train_grpo_step(
        self,
        trajectories: list[dict[str, Any]],
        out_lora_path: str | Path,
    ) -> dict[str, Any]:
        """Run 1 strictly-aligned GRPO optimization step over trajectories, save BF16 LoRA safetensors, return metrics."""
        t0 = time.time()
        train_dev = self.model.layers[LORA_LAYERS[0]].device
        prev_dev = self.model.devices[0]
        if train_dev.type == "npu":
            torch.npu.set_device(train_dev)
        try:
            return self._train_grpo_step_impl(trajectories, out_lora_path, t0)
        finally:
            if prev_dev.type == "npu":
                torch.npu.set_device(prev_dev)

    def _train_grpo_step_impl(
        self,
        trajectories: list[dict[str, Any]],
        out_lora_path: str | Path,
        t0: float,
    ) -> dict[str, Any]:
        self.optimizer.zero_grad(set_to_none=True)

        active_list = [tr for tr in trajectories if len(tr["gen_token_ids"]) > 0]
        total_tokens = sum(len(tr["gen_token_ids"]) for tr in active_list)
        total_loss_val = 0.0

        # Pre-update train-forward vs H20 rollout & 950DT verifier parity audit accumulators
        train_vs_rollout_bit_diffs = 0
        train_vs_verify_bit_diffs = 0
        train_vs_rollout_max_abs = 0.0
        train_vs_rollout_prob_max = 0.0
        train_vs_rollout_kl_sum = 0.0
        train_pre_update_ratio_max_err = 0.0
        train_pre_update_clipped_tokens = 0
        audited_tokens = 0

        mb = self.train_micro_batch
        for mb0 in range(0, len(active_list), mb):
            mb_trajs = active_list[mb0 : mb0 + mb]
            new_lp_all, traj_slices = self._forward_microbatch_canonical_logprobs(mb_trajs)

            # Build packed rollout_lp (H20 vLLM) and advantages matching new_lp_all
            rollout_lp_list: list[float] = []
            adv_list: list[float] = []
            for tr, (gs, ge) in zip(mb_trajs, traj_slices):
                g_len = ge - gs
                r_lps = [float(v) for v in tr["rollout_logprobs"]]
                assert len(r_lps) == g_len, f"rollout_logprobs len {len(r_lps)} != gen_len {g_len}"
                rollout_lp_list.extend(r_lps)
                adv_list.extend([float(tr["advantage"])] * g_len)

                # Bitwise & numerical audit of trainer's actual differentiable forward `new_lp`
                new_slice_cpu = new_lp_all[gs:ge].detach().cpu().tolist()
                new_u32 = [_f32_u32(v) for v in new_slice_cpu]
                r_u32 = [int(v) for v in tr["rollout_logprobs_u32"]]
                train_vs_rollout_bit_diffs += sum(a != b for a, b in zip(new_u32, r_u32))

                if "old_logprobs" in tr:
                    v_u32 = [_f32_u32(v) for v in tr["old_logprobs"]]
                    train_vs_verify_bit_diffs += sum(a != b for a, b in zip(new_u32, v_u32))

                for a, b in zip(new_slice_cpu, r_lps):
                    diff = a - b
                    ad = abs(diff)
                    if ad > train_vs_rollout_max_abs:
                        train_vs_rollout_max_abs = ad
                    pd = abs(math.exp(a) - math.exp(b))
                    if pd > train_vs_rollout_prob_max:
                        train_vs_rollout_prob_max = pd
                    # Nonnegative Schulman KL estimator: exp(delta) - delta - 1
                    train_vs_rollout_kl_sum += math.exp(diff) - diff - 1.0
                    ratio_v = math.exp(max(-10.0, min(10.0, diff)))
                    r_err = abs(ratio_v - 1.0)
                    if r_err > train_pre_update_ratio_max_err:
                        train_pre_update_ratio_max_err = r_err
                    if r_err > self.clip_eps:
                        train_pre_update_clipped_tokens += 1
                audited_tokens += g_len

            rollout_lp_t = torch.tensor(rollout_lp_list, dtype=torch.float32, device=new_lp_all.device)
            adv_t = torch.tensor(adv_list, dtype=torch.float32, device=new_lp_all.device)

            # Standard GRPO PPO clipped surrogate objective directly against H20 rollout_lp
            log_ratio = (new_lp_all - rollout_lp_t).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            loss_mb = -torch.minimum(surr1, surr2).sum() / float(max(1, total_tokens))
            loss_mb.backward()
            total_loss_val += float(loss_mb.detach().cpu().item())
            del new_lp_all, rollout_lp_t, adv_t, log_ratio, ratio, surr1, surr2, loss_mb
            if self.model.devices[-1].type == "npu":
                torch.npu.empty_cache()

        # Hard parity gate on the trainer's actual differentiable forward!
        assert train_vs_rollout_bit_diffs == 0, (
            f"Trainer canonical forward diverged from H20 rollout! bit_diffs={train_vs_rollout_bit_diffs}, "
            f"max_abs={train_vs_rollout_max_abs}"
        )
        assert train_vs_verify_bit_diffs == 0, (
            f"Trainer canonical forward diverged from 950DT vllm-ascend verifier! bit_diffs={train_vs_verify_bit_diffs}"
        )

        # Global grad norm clipping across all LoRA parameters
        sq_sum = 0.0
        for p in self.lora_params.parameters():
            if p.grad is not None:
                sq_sum += float(p.grad.detach().float().square().sum().cpu().item())
        grad_norm = math.sqrt(sq_sum)
        if grad_norm > self.grad_clip and grad_norm > 0.0:
            scale_g = self.grad_clip / (grad_norm + 1e-6)
            for p in self.lora_params.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale_g)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        # Export canonical BF16 LoRA safetensors + deterministic SHA-256
        sd: dict[str, torch.Tensor] = {}
        h_sha = hashlib.sha256()
        for lid in LORA_LAYERS:
            for name in LORA_TARGETS:
                ak = f"layers.{lid}.{name}.lora_A"
                bk = f"layers.{lid}.{name}.lora_B"
                sd[ak] = self.lora_params[f"l{lid}_{name}_A"].detach().cpu().to(torch.bfloat16).contiguous()
                sd[bk] = self.lora_params[f"l{lid}_{name}_B"].detach().cpu().to(torch.bfloat16).contiguous()
        for k in sorted(sd.keys()):
            h_sha.update(k.encode("utf-8"))
            h_sha.update(sd[k].view(torch.uint8).numpy().tobytes())
        out_path = Path(out_lora_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(out_path))

        b_l2 = math.sqrt(
            sum(float(sd[k].float().square().sum().item()) for k in sd if k.endswith(".lora_B"))
        )
        return {
            "grpo_loss": round(total_loss_val, 6),
            "grad_norm": round(grad_norm, 6),
            "lora_B_l2_norm": round(b_l2, 6),
            "lora_sha256": h_sha.hexdigest(),
            "active_trajs": len(active_list),
            "total_tokens": total_tokens,
            "train_vs_rollout_bit_diffs": train_vs_rollout_bit_diffs,
            "train_vs_verify_bit_diffs": train_vs_verify_bit_diffs,
            "train_vs_rollout_logp_max_abs_diff": train_vs_rollout_max_abs,
            "train_vs_rollout_rollout_probs_diff_max": train_vs_rollout_prob_max,
            "train_vs_rollout_ppo_kl": train_vs_rollout_kl_sum / float(max(1, audited_tokens)),
            "train_pre_update_ratio_max_abs_err": train_pre_update_ratio_max_err,
            "train_pre_update_clip_frac": train_pre_update_clipped_tokens / float(max(1, audited_tokens)),
            "train_s": round(time.time() - t0, 2),
        }
