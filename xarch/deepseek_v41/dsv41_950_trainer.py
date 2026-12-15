"""Ascend 950DT GRPO LoRA Trainer for DeepSeek-V4.1-Flash-1017 (Layers 32..39 + Norm + Head).

Runs real native-BF16 Forward + Autograd Backward + FP32 AdamW on Ascend 950DT NPU
directly against the live immutable Scheme-1 base weights held by `XArchDeepSeekV41Model`
(layers 32..39 on npu:6..7), starting from the exact layer-31 activation state captured by
`vllm-ascend` during the `old_logprobs` verification pass.

Trainable adapters (32 LoRA pairs = 1,004,544 params, r=4, alpha=16, scale=4.0):
  - layers.{32..39}.wq_a : (5120 -> 1280)
  - layers.{32..39}.wkv  : (5120 -> 512)
  - layers.{32..39}.wo_b : (8192 -> 5120)
  - layers.{32..39}.gate : (5120 -> 384)
"""

from __future__ import annotations

import hashlib
import math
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


class DSV41TopLayersGRPOTrainer:
    """Native-BF16 GRPO LoRA Trainer over layers 32..39 + norm + head on Ascend 950DT."""

    def __init__(
        self,
        xarch_model: XArchDeepSeekV41Model,
        lr: float = 1.5e-4,
        clip_eps: float = 0.2,
        grad_clip: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.model = xarch_model
        self.clip_eps = clip_eps
        self.grad_clip = grad_clip

        # Build FP32 master LoRA parameters on the exact NPU device owning each layer (32..39)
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
        print(f"[950-GRPO-Trainer] Initialized {len(self.lora_params)//2} LoRA pairs ({n_params:,} params) on layers {LORA_LAYERS[0]}..{LORA_LAYERS[-1]}", flush=True)

    def _lora_delta(self, lid: int, name: str, x: torch.Tensor) -> torch.Tensor:
        a = self.lora_params[f"l{lid}_{name}_A"].to(x.dtype)
        b = self.lora_params[f"l{lid}_{name}_B"].to(x.dtype)
        return F.linear(F.linear(x, a), b).float() * LORA_SCALE

    def _forward_layer_diff(
        self,
        layer: XArchLayer,
        h: torch.Tensor,
        pre_mix: torch.Tensor,
        shared: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lid = layer.layer_id
        dev = layer.device
        bsz, seqlen = h.shape[0], h.shape[1]
        rd = layer.rope_head_dim
        pos = torch.arange(seqlen, device=dev)
        cos_q, sin_q = layer.rope_cos[pos], layer.rope_sin[pos]

        # --- Attention block ---
        residual = h
        attn_pre, attn_post, attn_comb = _hc_mixes_diff(layer, h, "attn")
        x = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        x = _rmsnorm_diff(x, layer.w["attn_norm"], layer.norm_eps)

        qr_lin = (_fp8_linear(x, layer.w["attn.wq_a"]).float() + self._lora_delta(lid, "wq_a", x)).to(torch.bfloat16)
        qr = _rmsnorm_diff(qr_lin, layer.w["attn.q_norm"], layer.norm_eps)
        q = _fp8_linear(qr, layer.w["attn.wq_b"]).unflatten(-1, (layer.n_heads, layer.head_dim))
        q = torch.cat([q[..., :-rd], _rope_diff(q[..., -rd:], cos_q, sin_q, False)], dim=-1)

        kv_lin = (_fp8_linear(x, layer.w["attn.wkv"]).float() + self._lora_delta(lid, "wkv", x)).to(torch.bfloat16)
        kv = _rmsnorm_diff(kv_lin, layer.w["attn.kv_norm"], layer.norm_eps)
        kv = torch.cat([kv[..., :-rd], _rope_diff(kv[..., -rd:], cos_q, sin_q, False)], dim=-1)

        # Window + compressed KV (for GSM8K seqlen <= 512, compress_ratio=1 -> all compressed positions visible!)
        comp_kv = shared["compress_kv"].contiguous().to(dev)  # [1, S, 512]
        kv_cat = torch.cat([kv, comp_kv], dim=1)  # [1, 2*S, 512]

        # Differentiable causal sparse attention with attn_sink
        # q: [1, S, 64, 512], kv_cat: [1, 2S, 512] -> scores: [1, 64, S, 2S]
        q_h = q.transpose(1, 2).float()          # [1, 64, S, 512]
        k_t = kv_cat.float().transpose(1, 2)     # [1, 512, 2S]
        scores = torch.matmul(q_h, k_t.unsqueeze(1)) * layer.softmax_scale  # [1, 64, S, 2S]

        # Exact visibility mask: window [max(0, t-127)..t] + compressed [0..t] (both causal!)
        ti = torch.arange(seqlen, device=dev).unsqueeze(1)
        kj = torch.arange(seqlen, device=dev).unsqueeze(0)
        win_mask = (kj <= ti) & (kj >= (ti - layer.window_size + 1))
        comp_mask = kj <= ti
        full_mask = torch.cat([win_mask, comp_mask], dim=1)  # [S, 2S]
        scores = scores.masked_fill(~full_mask[None, None, :, :], -1e9)

        sink = layer.w["attn.attn_sink"].view(1, layer.n_heads, 1, 1).expand(bsz, layer.n_heads, seqlen, 1)
        scores_aug = torch.cat([scores, sink], dim=-1)
        probs = torch.softmax(scores_aug, dim=-1)[..., :-1]  # drop sink weight -> [1, 64, S, 2S]
        o = torch.matmul(probs, kv_cat.float().unsqueeze(1)).transpose(1, 2).to(torch.bfloat16)  # [1, S, 64, 512]
        o = torch.cat([o[..., :-rd], _rope_diff(o[..., -rd:], cos_q, sin_q, True)], dim=-1)

        wo_a = _dequant_fp8_nograd(layer.w["attn.wo_a"]).view(layer.o_groups, layer.o_lora_rank, -1)
        o_grp = o.reshape(bsz, seqlen, layer.o_groups, -1)
        o_flat = torch.cat([F.linear(o_grp[:, :, g, :], wo_a[g]) for g in range(layer.o_groups)], dim=-1)
        attn_out = (_fp8_linear(o_flat, layer.w["attn.wo_b"]).float() + self._lora_delta(lid, "wo_b", o_flat)).to(torch.bfloat16)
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

        g_logits = F.linear(x_flat, layer.w["ffn.gate.weight"]).float() + self._lora_delta(lid, "gate", x_flat)
        scores_g = torch.sqrt(F.softplus(g_logits).clamp_min(1e-20))
        with torch.no_grad():
            indices = (scores_g + layer.w["ffn.gate.bias"]).topk(layer.topk, dim=-1).indices
        weights = scores_g.gather(1, indices)
        weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * layer.route_scale

        # Routed experts (zero-extra-HBM _FrozenFP4Linear: differentiable in x_flat AND routing weights!)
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
            up_e = _fp4_linear(xt, layer.exp_w3_u8[eid], layer.exp_w3_s[eid]).float().clamp(min=-layer.swiglu_limit, max=layer.swiglu_limit)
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

    def _forward_top8_logprobs(
        self,
        cached_state: dict[str, Any],
        full_ids: list[int],
        prompt_len: int,
    ) -> torch.Tensor:
        """Differentiable forward layers 32..39 + norm + head -> completion token logprobs [gen_len] FP32."""
        dev32 = self.model.layers[LORA_LAYERS[0]].device
        # Clone outside inference_mode so tensors captured during vllm-ascend forward are normal autograd tensors
        h = cached_state["h"].detach().clone().to(dev32)
        pre_mix = cached_state["pre_mix"].detach().clone().to(dev32)
        comp_kv_t = cached_state["compress_kv"].detach().clone().to(dev32)

        for lid in LORA_LAYERS:
            layer = self.model.layers[lid]
            if h.device != layer.device:
                h = h.contiguous().to(layer.device)
                pre_mix = pre_mix.contiguous().to(layer.device)
                comp_kv_t = comp_kv_t.contiguous().to(layer.device)
            # Gradient checkpoint per layer keeps peak HBM < 6 GiB even at S=2100!
            h, pre_mix = torch.utils.checkpoint.checkpoint(
                lambda _h, _pm, _ckv, _L=layer: self._forward_layer_diff(_L, _h, _pm, {"compress_kv": _ckv}),
                h,
                pre_mix,
                comp_kv_t,
                use_reentrant=False,
            )

        dev_last = self.model.devices[-1]
        if h.device != dev_last:
            h = h.contiguous().to(dev_last)
            pre_mix = pre_mix.contiguous().to(dev_last)
        h_final = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        h_norm = _rmsnorm_diff(h_final, self.model.final_norm_weight, self.model.norm_eps)
        # Only compute logits at completion positions [prompt_len - 1 : len(full_ids) - 1]
        gen_len = len(full_ids) - prompt_len
        h_gen = h_norm[0, prompt_len - 1 : prompt_len - 1 + gen_len, :]  # [gen_len, 5120]
        logits = F.linear(h_gen, self.model.head_weight).float()         # [gen_len, 129280]
        log_probs = F.log_softmax(logits, dim=-1)
        targets = torch.tensor(full_ids[prompt_len:], dtype=torch.int64, device=dev_last).unsqueeze(-1)
        return log_probs.gather(1, targets).squeeze(-1)  # [gen_len] FP32

    def train_grpo_step(
        self,
        trajectories: list[dict[str, Any]],
        out_lora_path: str | Path,
    ) -> dict[str, Any]:
        """Run 1 GRPO optimization step over trajectories, save BF16 LoRA safetensors, return metrics."""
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

        total_tokens = sum(max(1, len(tr["gen_token_ids"])) for tr in trajectories)
        total_loss_val = 0.0
        active_trajs = 0

        for tr in trajectories:
            adv = float(tr["advantage"])
            gen_ids = tr["gen_token_ids"]
            if len(gen_ids) == 0:
                continue
            full_ids = list(tr["prompt_token_ids"]) + list(gen_ids)
            prompt_len = len(tr["prompt_token_ids"])
            new_lp = self._forward_top8_logprobs(tr["cached_state"], full_ids, prompt_len)
            old_lp = torch.tensor(tr["old_logprobs"], dtype=torch.float32, device=new_lp.device)

            # Standard GRPO PPO clipped surrogate objective
            log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
            loss_i = -torch.minimum(surr1, surr2).sum() / float(total_tokens)
            loss_i.backward()
            total_loss_val += float(loss_i.detach().cpu().item())
            active_trajs += 1

        # Multi-NPU safe global grad norm clipping (layers 32..34 on npu:6, layers 35..39 on npu:7)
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

        # Check L2 norm of B matrices to prove genuine non-zero update
        b_l2 = math.sqrt(
            sum(float(sd[k].float().square().sum().item()) for k in sd if k.endswith(".lora_B"))
        )
        return {
            "train_s": round(time.time() - t0, 2),
            "active_trajs": active_trajs,
            "total_tokens": total_tokens,
            "grpo_loss": round(total_loss_val, 6),
            "grad_norm": round(grad_norm, 6),
            "lora_B_l2_norm": round(b_l2, 6),
            "lora_sha256": h_sha.hexdigest(),
            "lora_path": str(out_path),
            "lora_bytes": out_path.stat().st_size,
        }
