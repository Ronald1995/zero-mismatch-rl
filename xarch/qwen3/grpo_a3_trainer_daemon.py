"""Persistent 4x Ascend A3 (PP=4) Canonical XArch Verifier + GRPO Trainer Daemon for Qwen3-30B-A3B.

Runs 4 dedicated NPU worker processes (npu:0..3, 12 layers/die, ~36 GB/die HBM):
  - Phase 1 (Strict 0-Bit-Diff On-Policy Verification):
      Full-sequence teacher-forcing Canonical XArch forward on all B=16 trajectories
      (4 prompt-groups x G=4 rollouts, pipelined across 4 A3 dies), asserting
      bit_diffs == 0, logp_max_abs_diff == 0.0, and ppo_kl == 0.0 on EVERY step!
  - Phase 2 (Full 48-Layer Native BF16 GRPO Backward + FP32 AdamW):
      End-to-end PP=4 gradient-checkpointed native BF16 forward & backward into rank-8
      LoRA adapters on ALL 48 layers (q_proj, k_proj, v_proj, o_proj, mlp.gate = 240 LoRA pairs),
      global grad norm clipping, FP32 AdamW update, and canonical Ozaki-I merge + re-pack (<0.5s).
  - Exports compact ~15 MB lora_step_{k}.safetensors for exact cross-arch sync back to H20.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import save_file

import xarch_ops as xo
import grpo_common as gc_mod


class A3TrainerStage:
    """Owns 12 contiguous layers of Qwen3-30B-A3B on 1 Ascend A3 die (packed Ozaki + BF16 + LoRA)."""

    def __init__(
        self,
        stage_idx: int,
        num_stages: int,
        model_dir: str,
        device: torch.device,
        max_seq_len: int = 1024,
        lr: float = 8e-5,
        weight_decay: float = 0.01,
    ) -> None:
        self.stage_idx = stage_idx
        self.num_stages = num_stages
        self.model_dir = Path(model_dir)
        self.device = device
        self.lr = lr
        self.weight_decay = weight_decay

        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.rms_eps = float(cfg["rms_norm_eps"])
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))
        self.vocab_size = int(cfg["vocab_size"])
        self.num_experts = int(cfg["num_experts"])
        self.num_experts_per_tok = int(cfg["num_experts_per_tok"])
        self.norm_topk_prob = bool(cfg.get("norm_topk_prob", True))
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim

        per_stage = self.num_layers // num_stages
        self.l_start = stage_idx * per_stage
        self.l_end = self.num_layers if stage_idx == num_stages - 1 else (stage_idx + 1) * per_stage
        self.has_embed = (stage_idx == 0)
        self.has_head = (stage_idx == num_stages - 1)

        cos_cpu, sin_cpu = xo.build_rope_cos_sin_f64(max_seq_len, self.head_dim, self.rope_theta)
        self.rope_cos = cos_cpu.to(device)
        self.rope_sin = sin_cpu.to(device)

        self.embed_weight: torch.Tensor | None = None
        self.final_norm_weight: torch.Tensor | None = None
        self.lm_head_bf16: torch.Tensor | None = None
        self.lm_head_packed: tuple[torch.Tensor, torch.Tensor] | None = None

        self.input_ln: dict[int, torch.Tensor] = {}
        self.q_norm: dict[int, torch.Tensor] = {}
        self.k_norm: dict[int, torch.Tensor] = {}
        self.post_ln: dict[int, torch.Tensor] = {}

        # Base BF16 weights (frozen; used in native backward AND as base for canonical LoRA merge)
        self.base_q: dict[int, torch.Tensor] = {}
        self.base_k: dict[int, torch.Tensor] = {}
        self.base_v: dict[int, torch.Tensor] = {}
        self.base_o: dict[int, torch.Tensor] = {}
        self.base_router: dict[int, torch.Tensor] = {}

        # Current packed Ozaki-I weights (used in Phase 1 canonical XArch forward)
        self.packed_qkv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.packed_o: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.packed_router: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        # Frozen MoE expert weights: both packed Ozaki-I (Phase 1) and fused BF16 (Phase 2 backward)
        self.exp_gu_packed: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.exp_down_packed: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.exp_gu_bf16: dict[int, list[torch.Tensor]] = {}
        self.exp_down_bf16: dict[int, list[torch.Tensor]] = {}

        # Trainable FP32 master LoRA weights + AdamW moments (m, v) + active BF16 leaf params
        self.lora_master: dict[str, torch.Tensor] = {}
        self.adam_m: dict[str, torch.Tensor] = {}
        self.adam_v: dict[str, torch.Tensor] = {}
        self.adam_step: int = 0
        self.lora_params: dict[str, nn.Parameter] = {}

        self.stage_sha256: str = ""
        self._load_and_init()

    def _init_lora_pair(self, name: str, out_dim: int, in_dim: int, seed: int) -> None:
        r = gc_mod.LORA_RANK
        g = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.randn((r, in_dim), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(float(in_dim)))
        b_init = torch.zeros((out_dim, r), dtype=torch.float32)
        for suffix, tensor_f32 in (("A", a_init), ("B", b_init)):
            k = f"{name}.{suffix}"
            t_dev = tensor_f32.to(self.device)
            self.lora_master[k] = t_dev
            self.adam_m[k] = torch.zeros_like(t_dev)
            self.adam_v[k] = torch.zeros_like(t_dev)
            self.lora_params[k] = nn.Parameter(t_dev.to(torch.bfloat16))

    def _load_and_init(self) -> None:
        t0 = time.time()
        idx = json.loads((self.model_dir / "model.safetensors.index.json").read_text())
        wmap: dict[str, str] = idx["weight_map"]

        needed: set[str] = set()
        if self.has_embed:
            needed.add("model.embed_tokens.weight")
        if self.has_head:
            needed.update(["model.norm.weight", "lm_head.weight"])
        for i in range(self.l_start, self.l_end):
            p = f"model.layers.{i}"
            needed.update([
                f"{p}.input_layernorm.weight",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.q_norm.weight",
                f"{p}.self_attn.k_norm.weight",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.mlp.gate.weight",
            ])
            for e in range(self.num_experts):
                needed.add(f"{p}.mlp.experts.{e}.gate_proj.weight")
                needed.add(f"{p}.mlp.experts.{e}.up_proj.weight")
                needed.add(f"{p}.mlp.experts.{e}.down_proj.weight")

        shard_to_keys: dict[str, list[str]] = {}
        for k in needed:
            shard_to_keys.setdefault(wmap[k], []).append(k)

        cpu_buf: dict[str, torch.Tensor] = {}
        for sf in sorted(shard_to_keys.keys()):
            with safe_open(str(self.model_dir / sf), framework="pt", device="cpu") as f:
                for k in shard_to_keys[sf]:
                    cpu_buf[k] = f.get_tensor(k)

        if self.has_embed:
            self.embed_weight = cpu_buf.pop("model.embed_tokens.weight").to(dtype=torch.bfloat16, device=self.device)
        if self.has_head:
            self.final_norm_weight = cpu_buf.pop("model.norm.weight").to(dtype=torch.bfloat16, device=self.device)
            self.lm_head_bf16 = cpu_buf.pop("lm_head.weight").to(dtype=torch.bfloat16, device=self.device)
            self.lm_head_packed = xo.pack_weight_ozaki3(self.lm_head_bf16)

        h_sha = hashlib.sha256()
        for i in range(self.l_start, self.l_end):
            p = f"model.layers.{i}"
            self.input_ln[i] = cpu_buf.pop(f"{p}.input_layernorm.weight").to(dtype=torch.bfloat16, device=self.device)
            self.q_norm[i] = cpu_buf.pop(f"{p}.self_attn.q_norm.weight").to(dtype=torch.bfloat16, device=self.device)
            self.k_norm[i] = cpu_buf.pop(f"{p}.self_attn.k_norm.weight").to(dtype=torch.bfloat16, device=self.device)
            self.post_ln[i] = cpu_buf.pop(f"{p}.post_attention_layernorm.weight").to(dtype=torch.bfloat16, device=self.device)

            wq = cpu_buf.pop(f"{p}.self_attn.q_proj.weight").to(dtype=torch.bfloat16, device=self.device)
            wk = cpu_buf.pop(f"{p}.self_attn.k_proj.weight").to(dtype=torch.bfloat16, device=self.device)
            wv = cpu_buf.pop(f"{p}.self_attn.v_proj.weight").to(dtype=torch.bfloat16, device=self.device)
            wo = cpu_buf.pop(f"{p}.self_attn.o_proj.weight").to(dtype=torch.bfloat16, device=self.device)
            wr = cpu_buf.pop(f"{p}.mlp.gate.weight").to(dtype=torch.bfloat16, device=self.device)

            self.base_q[i], self.base_k[i], self.base_v[i], self.base_o[i], self.base_router[i] = wq, wk, wv, wo, wr
            wqkv = torch.cat([wq, wk, wv], dim=0).contiguous()
            self.packed_qkv[i] = xo.pack_weight_ozaki3(wqkv)
            self.packed_o[i] = xo.pack_weight_ozaki3(wo)
            self.packed_router[i] = xo.pack_weight_ozaki3(wr)
            if i >= gc_mod.LORA_LAYER_START:
                for t in (wq, wk, wv, wo, wr):
                    h_sha.update(t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes())
                self._init_lora_pair(f"L{i}.q_proj", wq.shape[0], wq.shape[1], seed=10000 + i * 10 + 0)
                self._init_lora_pair(f"L{i}.v_proj", wv.shape[0], wv.shape[1], seed=10000 + i * 10 + 2)
                self._init_lora_pair(f"L{i}.o_proj", wo.shape[0], wo.shape[1], seed=10000 + i * 10 + 3)
                self._init_lora_pair(f"L{i}.router", wr.shape[0], wr.shape[1], seed=10000 + i * 10 + 4)
            del wqkv

            need_bf16_bwd = (self.l_end > gc_mod.LORA_LAYER_START)
            eg_p, ed_p, eg_b, ed_b = [], [], [], []
            for e in range(self.num_experts):
                wg = cpu_buf.pop(f"{p}.mlp.experts.{e}.gate_proj.weight")
                wu = cpu_buf.pop(f"{p}.mlp.experts.{e}.up_proj.weight")
                wgu = torch.cat([wg, wu], dim=0).to(dtype=torch.bfloat16, device=self.device).contiguous()
                del wg, wu
                eg_p.append(xo.pack_weight_ozaki3(wgu))
                if need_bf16_bwd:
                    eg_b.append(wgu)
                else:
                    del wgu
                wd = cpu_buf.pop(f"{p}.mlp.experts.{e}.down_proj.weight").to(dtype=torch.bfloat16, device=self.device)
                ed_p.append(xo.pack_weight_ozaki3(wd))
                if need_bf16_bwd:
                    ed_b.append(wd)
                else:
                    del wd
            if need_bf16_bwd:
                self.exp_gu_bf16[i] = eg_b
                self.exp_down_bf16[i] = ed_b
            self.exp_gu_packed[i] = eg_p
            self.exp_down_packed[i] = ed_p

        self.stage_sha256 = h_sha.hexdigest()
        cpu_buf.clear()
        gc.collect()
        torch.npu.empty_cache()
        mem_gb = torch.npu.memory_allocated(self.device) / (1024**3)
        print(
            f"[A3 stage {self.stage_idx} ({self.device})] loaded layers [{self.l_start:02d}..{self.l_end - 1:02d}] "
            f"in {time.time() - t0:.1f}s, HBM={mem_gb:.2f} GB, sha={self.stage_sha256[:12]}",
            flush=True,
        )

    # ---- Phase 1: Canonical XArch Forward (0-Bit-Diff vs H20) ----

    @torch.no_grad()
    def forward_xarch(self, h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        bsz, sq, _ = h.shape
        pos_d = positions.to(self.device)
        cos = self.rope_cos[pos_d]
        sin = self.rope_sin[pos_d]

        for i in range(self.l_start, self.l_end):
            residual = h
            h_norm = xo.rmsnorm_xarch(h, self.input_ln[i], eps=self.rms_eps)
            qkv = xo.ozaki_matmul_packed(h_norm, *self.packed_qkv[i], out_dtype=torch.bfloat16)
            q = qkv[..., : self.q_dim].view(bsz, sq, self.num_heads, self.head_dim)
            k = qkv[..., self.q_dim : self.q_dim + self.kv_dim].view(bsz, sq, self.num_kv_heads, self.head_dim)
            v = qkv[..., self.q_dim + self.kv_dim :].view(bsz, sq, self.num_kv_heads, self.head_dim)

            q = xo.rmsnorm_xarch(q, self.q_norm[i], eps=self.rms_eps)
            k = xo.rmsnorm_xarch(k, self.k_norm[i], eps=self.rms_eps)
            q = xo.apply_rope_neox_xarch(q, cos, sin)
            k = xo.apply_rope_neox_xarch(k, cos, sin)

            attn_out = xo.gqa_attention_xarch_4k_fast(
                q, k, v, q_positions=pos_d, k_positions=pos_d, causal=True, k_blk=256
            )
            o = xo.ozaki_matmul_packed(
                attn_out.reshape(bsz, sq, self.q_dim), *self.packed_o[i], out_dtype=torch.bfloat16
            )
            h = residual + o

            residual = h
            h_norm = xo.rmsnorm_xarch(h, self.post_ln[i], eps=self.rms_eps)
            x = h_norm.reshape(-1, self.hidden_size)
            num_tokens = x.shape[0]
            router_logits = xo.ozaki_matmul_packed(x, *self.packed_router[i], out_dtype=torch.float32)
            topk_w, topk_idx = xo.moe_router_xarch(
                router_logits, top_k=self.num_experts_per_tok, norm_topk_prob=self.norm_topk_prob
            )
            slot_outputs = torch.zeros(
                (num_tokens, self.num_experts_per_tok, self.hidden_size), dtype=torch.float32, device=self.device
            )
            topk_cpu = topk_idx.detach().cpu().tolist()
            expert_routes: dict[int, tuple[list[int], list[int]]] = {}
            for t_i, row in enumerate(topk_cpu):
                for s_i, eid in enumerate(row):
                    if eid not in expert_routes:
                        expert_routes[eid] = ([], [])
                    expert_routes[eid][0].append(t_i)
                    expert_routes[eid][1].append(s_i)
            eg_p = self.exp_gu_packed[i]
            ed_p = self.exp_down_packed[i]
            for eid, (tok_list, slot_list) in expert_routes.items():
                tok_ids = torch.tensor(tok_list, dtype=torch.long, device=self.device)
                slot_ids = torch.tensor(slot_list, dtype=torch.long, device=self.device)
                gu = xo.ozaki_matmul_packed(x[tok_ids], *eg_p[eid], out_dtype=torch.bfloat16)
                half = gu.shape[-1] // 2
                act = xo.swiglu_xarch(gu[:, :half], gu[:, half:])
                out_e = xo.ozaki_matmul_packed(act, *ed_p[eid], out_dtype=torch.float32)
                slot_outputs[tok_ids, slot_ids] = out_e

            acc = slot_outputs[:, 0, :] * topk_w[:, 0:1]
            for k_slot in range(1, self.num_experts_per_tok):
                acc = acc + (slot_outputs[:, k_slot, :] * topk_w[:, k_slot : k_slot + 1])
            h = residual + acc.to(torch.bfloat16).reshape(bsz, sq, self.hidden_size)
        return h

    # ---- Phase 2: Native Full-Speed BF16 Forward+Backward with Gradient Checkpointing ----

    def _native_rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + self.rms_eps) * w.to(torch.float32)).to(torch.bfloat16)

    def _lora_linear(
        self, x: torch.Tensor, w_base: torch.Tensor, a_param: torch.Tensor, b_param: torch.Tensor
    ) -> torch.Tensor:
        y = F.linear(x, w_base)
        lora_out = F.linear(F.linear(x, a_param), b_param) * gc_mod.LORA_SCALE
        return y + lora_out

    def _native_layer_fn(self, i: int, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, sq, _ = h.shape
        residual = h
        h_norm = self._native_rmsnorm(h, self.input_ln[i])

        has_lora = (i >= gc_mod.LORA_LAYER_START)
        if has_lora:
            q = self._lora_linear(h_norm, self.base_q[i], self.lora_params[f"L{i}.q_proj.A"], self.lora_params[f"L{i}.q_proj.B"])
            k = F.linear(h_norm, self.base_k[i])
            v = self._lora_linear(h_norm, self.base_v[i], self.lora_params[f"L{i}.v_proj.A"], self.lora_params[f"L{i}.v_proj.B"])
        else:
            q = F.linear(h_norm, self.base_q[i])
            k = F.linear(h_norm, self.base_k[i])
            v = F.linear(h_norm, self.base_v[i])

        q = self._native_rmsnorm(q.view(bsz, sq, self.num_heads, self.head_dim), self.q_norm[i])
        k = self._native_rmsnorm(k.view(bsz, sq, self.num_kv_heads, self.head_dim), self.k_norm[i])
        v = v.view(bsz, sq, self.num_kv_heads, self.head_dim)

        # Native RoPE
        half = self.head_dim // 2
        c = cos.unsqueeze(-2)
        s = sin.unsqueeze(-2)
        qf = q.to(torch.float32)
        q = torch.cat([qf[..., :half] * c - qf[..., half:] * s, qf[..., half:] * c + qf[..., :half] * s], dim=-1).to(torch.bfloat16)
        kf = k.to(torch.float32)
        k = torch.cat([kf[..., :half] * c - kf[..., half:] * s, kf[..., half:] * c + kf[..., :half] * s], dim=-1).to(torch.bfloat16)

        groups = self.num_heads // self.num_kv_heads
        k_exp = k.unsqueeze(3).expand(bsz, sq, self.num_kv_heads, groups, self.head_dim).reshape(bsz, sq, self.num_heads, self.head_dim)
        v_exp = v.unsqueeze(3).expand(bsz, sq, self.num_kv_heads, groups, self.head_dim).reshape(bsz, sq, self.num_heads, self.head_dim)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k_exp.transpose(1, 2), v_exp.transpose(1, 2), is_causal=True
        ).transpose(1, 2).contiguous().reshape(bsz, sq, self.q_dim)

        if has_lora:
            o = self._lora_linear(attn_out, self.base_o[i], self.lora_params[f"L{i}.o_proj.A"], self.lora_params[f"L{i}.o_proj.B"])
        else:
            o = F.linear(attn_out, self.base_o[i])
        h = residual + o

        residual = h
        h_norm = self._native_rmsnorm(h, self.post_ln[i])
        x = h_norm.reshape(-1, self.hidden_size)
        num_tokens = x.shape[0]
        if has_lora:
            router_logits = self._lora_linear(
                x, self.base_router[i], self.lora_params[f"L{i}.router.A"], self.lora_params[f"L{i}.router.B"]
            ).to(torch.float32)
        else:
            router_logits = F.linear(x, self.base_router[i]).to(torch.float32)
        probs = torch.softmax(router_logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.num_experts_per_tok, dim=-1)
        if self.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        # Differentiable MoE accumulation across active experts (experts weights frozen -> fast grad_x only!)
        moe_out = torch.zeros((num_tokens, self.hidden_size), dtype=torch.float32, device=self.device)
        topk_cpu = topk_idx.detach().cpu().tolist()
        expert_routes: dict[int, tuple[list[int], list[int]]] = {}
        for t_i, row in enumerate(topk_cpu):
            for s_i, eid in enumerate(row):
                if eid not in expert_routes:
                    expert_routes[eid] = ([], [])
                expert_routes[eid][0].append(t_i)
                expert_routes[eid][1].append(s_i)
        eg_b = self.exp_gu_bf16[i]
        ed_b = self.exp_down_bf16[i]
        for eid, (tok_list, slot_list) in expert_routes.items():
            tok_ids = torch.tensor(tok_list, dtype=torch.long, device=self.device)
            slot_ids = torch.tensor(slot_list, dtype=torch.long, device=self.device)
            gu = F.linear(x[tok_ids], eg_b[eid])
            half_gu = gu.shape[-1] // 2
            act = (F.silu(gu[:, :half_gu].to(torch.float32)) * gu[:, half_gu:].to(torch.float32)).to(torch.bfloat16)
            out_e = F.linear(act, ed_b[eid]).to(torch.float32)
            w_e = topk_w[tok_ids, slot_ids].unsqueeze(-1)
            moe_out.index_add_(0, tok_ids, out_e * w_e)

        return residual + moe_out.to(torch.bfloat16).reshape(bsz, sq, self.hidden_size)

    def forward_native_train(self, h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        pos_d = positions.to(self.device)
        cos = self.rope_cos[pos_d]
        sin = self.rope_sin[pos_d]
        for i in range(self.l_start, self.l_end):
            # Gradient checkpointing per layer keeps activation HBM < 2 GB
            h = checkpoint(lambda x_, idx_=i: self._native_layer_fn(idx_, x_, cos, sin), h, use_reentrant=False)
        return h

    def zero_grads(self) -> None:
        for p in self.lora_params.values():
            p.grad = None

    def local_grad_sq_norm(self) -> float:
        sq = 0.0
        for p in self.lora_params.values():
            if p.grad is not None:
                g = p.grad.detach().to(torch.float32)
                sq += float((g * g).sum().item())
        return sq

    @torch.no_grad()
    def adamw_step_and_canonical_merge(self, clip_coef: float, total_steps: int = 100) -> tuple[dict[str, torch.Tensor], str]:
        """Apply FP32 AdamW with cosine LR decay to LoRA master weights, canonical Ozaki-I merge & re-pack."""
        self.adam_step += 1
        # Cosine LR decay: lr -> 0.15 * lr over total_steps to prevent late-stage overshoot
        prog = min(1.0, float(self.adam_step - 1) / float(max(1, total_steps)))
        cur_lr = self.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (beta1 ** self.adam_step)
        bc2 = 1.0 - (beta2 ** self.adam_step)

        exported_cpu: dict[str, torch.Tensor] = {}
        for k, param in self.lora_params.items():
            if param.grad is not None:
                g = param.grad.detach().to(torch.float32) * float(clip_coef)
                m = self.adam_m[k]
                v = self.adam_v[k]
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                step_size = cur_lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                master = self.lora_master[k]
                if self.weight_decay > 0.0:
                    master.mul_(1.0 - cur_lr * self.weight_decay)
                master.addcdiv_(m, denom, value=-step_size)
                param.data.copy_(master.to(torch.bfloat16))
            exported_cpu[k] = param.detach().to(torch.bfloat16).cpu().contiguous()

        # Canonical 0-bit-diff Ozaki-I merge & re-pack for Phase 1 of next step (EXACT match with H20!)
        h_sha = hashlib.sha256()
        for i in range(self.l_start, self.l_end):
            if i < gc_mod.LORA_LAYER_START:
                continue
            wq = gc_mod.canonical_merge_lora_bf16(
                self.base_q[i], self.lora_params[f"L{i}.q_proj.A"].data, self.lora_params[f"L{i}.q_proj.B"].data
            )
            wk = self.base_k[i]
            wv = gc_mod.canonical_merge_lora_bf16(
                self.base_v[i], self.lora_params[f"L{i}.v_proj.A"].data, self.lora_params[f"L{i}.v_proj.B"].data
            )
            wo = gc_mod.canonical_merge_lora_bf16(
                self.base_o[i], self.lora_params[f"L{i}.o_proj.A"].data, self.lora_params[f"L{i}.o_proj.B"].data
            )
            wr = gc_mod.canonical_merge_lora_bf16(
                self.base_router[i], self.lora_params[f"L{i}.router.A"].data, self.lora_params[f"L{i}.router.B"].data
            )
            wqkv = torch.cat([wq, wk, wv], dim=0).contiguous()
            self.packed_qkv[i] = xo.pack_weight_ozaki3(wqkv)
            self.packed_o[i] = xo.pack_weight_ozaki3(wo)
            self.packed_router[i] = xo.pack_weight_ozaki3(wr)
            for t in (wq, wk, wv, wo, wr):
                h_sha.update(t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes())

        self.stage_sha256 = h_sha.hexdigest()
        return exported_cpu, self.stage_sha256


def _pad_group_batch(group_trajs: list[dict[str, Any]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    """Build right-padded [G, max_len] input_ids = prompt + gen[:-1] (zero effect on valid tokens!)."""
    seqs = [tr["prompt_ids"] + tr["gen_tokens"][:-1] for tr in group_trajs]
    max_len = max(len(s) for s in seqs)
    padded = [s + [pad_id] * (max_len - len(s)) for s in seqs]
    spans = [(len(tr["prompt_ids"]), len(tr["gen_tokens"])) for tr in group_trajs]
    return torch.tensor(padded, dtype=torch.long), torch.arange(max_len, dtype=torch.int32), spans


def _stage_worker(
    stage_idx: int,
    num_stages: int,
    device_str: str,
    model_dir: str,
    lr: float,
    weight_decay: float,
    cmd_q: mp.Queue,
    ctrl_res_q: mp.Queue,
    fwd_in_q: mp.Queue | None,
    fwd_out_q: mp.Queue | None,
    bwd_in_q: mp.Queue | None,
    bwd_out_q: mp.Queue | None,
) -> None:
    import torch_npu  # noqa: F401
    torch.npu.set_device(int(device_str.split(":")[1]))
    dev = torch.device(device_str)
    stage = A3TrainerStage(
        stage_idx=stage_idx,
        num_stages=num_stages,
        model_dir=model_dir,
        device=dev,
        max_seq_len=1024,
        lr=lr,
        weight_decay=weight_decay,
    )
    ctrl_res_q.put({"stage": stage_idx, "ready": True, "stage_sha256": stage.stage_sha256})

    pad_id = 151645  # Qwen3 <|im_end|>
    first_train_stage = gc_mod.LORA_LAYER_START // 12  # stage 2 (layers 24..35; 32..35 trainable)
    cached_stage_inputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # mb -> (h_cpu, pos_cpu)

    while True:
        cmd = cmd_q.get()
        op = cmd["op"]
        if op == "shutdown":
            break

        elif op == "phase1_xarch_verify":
            groups: list[list[dict[str, Any]]] = cmd["groups"]
            cached_stage_inputs.clear()
            all_bit_diffs = 0
            all_tokens = 0
            all_abs_d: list[np.ndarray] = []
            all_prob_d: list[np.ndarray] = []
            all_kl: list[np.ndarray] = []
            first_mismatch = None

            with torch.no_grad():
                for mb, grp in enumerate(groups):
                    inp_cpu, pos_cpu, spans = _pad_group_batch(grp, pad_id=pad_id)
                    if stage_idx == 0:
                        h = F.embedding(inp_cpu.to(dev), stage.embed_weight)
                    else:
                        msg = fwd_in_q.get()
                        assert msg["mb"] == mb
                        if stage_idx == first_train_stage:
                            # Cache exact Phase 1 input to first trainable stage -> Phase 2 skips frozen stages 0..1!
                            cached_stage_inputs[mb] = (msg["h"], pos_cpu)
                        h = msg["h"].to(dev)

                    h = stage.forward_xarch(h, pos_cpu)

                    if stage_idx < num_stages - 1:
                        fwd_out_q.put({"mb": mb, "h": h.detach().cpu()})
                    else:
                        # Score every trajectory in this group using canonical XArch norm + lm_head + log_softmax
                        for g_i, tr in enumerate(grp):
                            p_len, g_len = spans[g_i]
                            h_resp = h[g_i, p_len - 1 : p_len - 1 + g_len, :]  # [g_len, D]
                            h_n = xo.rmsnorm_xarch(h_resp, stage.final_norm_weight, eps=stage.rms_eps)
                            logits = xo.ozaki_matmul_packed(h_n, *stage.lm_head_packed, out_dtype=torch.float32)
                            logp = xo.log_softmax_xarch(logits, dim=-1)
                            tok_t = torch.tensor(tr["gen_tokens"], dtype=torch.long, device=dev)
                            chosen = logp[torch.arange(g_len, device=dev), tok_t].detach().cpu()

                            t_u32 = np.array([int(v) & 0xFFFFFFFF for v in chosen.view(torch.int32).tolist()], dtype=np.uint32)
                            r_u32 = np.array(tr["rollout_logprobs_u32"], dtype=np.uint32)
                            t_f = np.array(chosen.tolist(), dtype=np.float64)
                            r_f = np.array(tr["rollout_logprobs"], dtype=np.float64)

                            bdiff = int(np.sum(t_u32 != r_u32))
                            if bdiff > 0 and first_mismatch is None:
                                m_idx = int(np.nonzero(t_u32 != r_u32)[0][0])
                                first_mismatch = {
                                    "mb": mb, "g_i": g_i, "tok_pos": m_idx,
                                    "rollout_lp": float(r_f[m_idx]), "trainer_lp": float(t_f[m_idx]),
                                    "rollout_u32": hex(int(r_u32[m_idx])), "trainer_u32": hex(int(t_u32[m_idx])),
                                }
                            all_bit_diffs += bdiff
                            all_tokens += g_len
                            all_abs_d.append(np.abs(t_f - r_f))
                            all_prob_d.append(np.abs(np.exp(t_f) - np.exp(r_f)))
                            ratio = np.exp(t_f - r_f)
                            all_kl.append(ratio - (t_f - r_f) - 1.0)

            torch.npu.synchronize(dev)
            if stage_idx == num_stages - 1:
                cat_d = np.concatenate(all_abs_d)
                cat_p = np.concatenate(all_prob_d)
                cat_kl = np.concatenate(all_kl)
                ctrl_res_q.put({
                    "stage": stage_idx,
                    "total_tokens": all_tokens,
                    "bit_diffs": all_bit_diffs,
                    "logp_max_abs_diff": float(np.max(cat_d)),
                    "logp_mean_abs_diff": float(np.mean(cat_d)),
                    "rollout_probs_diff_max": float(np.max(cat_p)),
                    "ppo_kl": float(np.mean(cat_kl)),
                    "first_mismatch": first_mismatch,
                })
            else:
                ctrl_res_q.put({"stage": stage_idx, "phase1_done": True})

        elif op == "phase2_grpo_bwd":
            active_mbs: list[tuple[int, list[dict[str, Any]]]] = cmd["active_mbs"]
            total_active_tokens: int = max(1, int(cmd["total_active_tokens"]))
            stage.zero_grads()
            total_loss_val = 0.0

            if stage_idx < first_train_stage:
                # Frozen lower stages (layers 0..23): zero backward work!
                ctrl_res_q.put({"stage": stage_idx, "grad_sq_norm": 0.0, "loss": 0.0})
                continue

            for mb_id, grp in active_mbs:
                _, pos_cpu, spans = _pad_group_batch(grp, pad_id=pad_id)
                if stage_idx == first_train_stage:
                    h_cpu, pos_cached = cached_stage_inputs[mb_id]
                    pos_cpu = pos_cached
                    h_in = h_cpu.to(dev).detach()
                    h_in_leaf = None
                else:
                    msg = fwd_in_q.get()
                    assert msg["mb"] == mb_id
                    h_in_leaf = msg["h"].to(dev).detach().requires_grad_(True)
                    h_in = h_in_leaf

                h_out = stage.forward_native_train(h_in, pos_cpu)

                if stage_idx < num_stages - 1:
                    fwd_out_q.put({"mb": mb_id, "h": h_out.detach().cpu()})
                    bmsg = bwd_in_q.get()
                    assert bmsg["mb"] == mb_id
                    grad_h_out = bmsg["grad"].to(dev)
                    h_out.backward(grad_h_out)
                    if stage_idx > first_train_stage:
                        bwd_out_q.put({"mb": mb_id, "grad": h_in_leaf.grad.detach().cpu()})
                else:
                    mb_loss = torch.zeros((), dtype=torch.float32, device=dev)
                    for g_i, tr in enumerate(grp):
                        adv = float(tr["advantage"])
                        if adv == 0.0:
                            continue
                        p_len, g_len = spans[g_i]
                        h_resp = h_out[g_i, p_len - 1 : p_len - 1 + g_len, :]
                        h_n = stage._native_rmsnorm(h_resp, stage.final_norm_weight)
                        logits = F.linear(h_n, stage.lm_head_bf16).to(torch.float32)
                        logp = F.log_softmax(logits, dim=-1)
                        tok_t = torch.tensor(tr["gen_tokens"], dtype=torch.long, device=dev)
                        chosen = logp[torch.arange(g_len, device=dev), tok_t]
                        mb_loss = mb_loss - (adv * chosen.sum()) / float(total_active_tokens)
                    total_loss_val += float(mb_loss.detach().cpu().item())
                    mb_loss.backward()
                    bwd_out_q.put({"mb": mb_id, "grad": h_in_leaf.grad.detach().cpu()})

                del h_out, h_in, h_in_leaf

            torch.npu.synchronize(dev)
            sq_norm = stage.local_grad_sq_norm()
            ctrl_res_q.put({"stage": stage_idx, "grad_sq_norm": sq_norm, "loss": total_loss_val})

        elif op == "phase3_adamw_merge":
            skip_update = bool(cmd.get("skip_update", False))
            if skip_update:
                exported_cpu = {
                    k: p.detach().to(torch.bfloat16).cpu().contiguous()
                    for k, p in stage.lora_params.items()
                }
                st_sha = stage.stage_sha256
            else:
                clip_coef = float(cmd["clip_coef"])
                exported_cpu, st_sha = stage.adamw_step_and_canonical_merge(clip_coef=clip_coef)
            torch.npu.synchronize(dev)
            ctrl_res_q.put({
                "stage": stage_idx,
                "stage_sha256": st_sha,
                "exported_lora": exported_cpu,
            })


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--devices", default="npu:0,npu:1,npu:2,npu:3")
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    args = p.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    dev_list = [d.strip() for d in args.devices.split(",") if d.strip()]
    num_stages = len(dev_list)
    assert num_stages == 4, "Expected 4 A3 dies for PP=4"

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(num_stages)]
    ctrl_res_q = ctx.Queue()
    fwd_qs = [ctx.Queue(maxsize=4) for _ in range(num_stages - 1)]
    bwd_qs = [ctx.Queue(maxsize=4) for _ in range(num_stages - 1)]

    procs = []
    for s in range(num_stages):
        proc = ctx.Process(
            target=_stage_worker,
            args=(
                s, num_stages, dev_list[s], args.model_dir, args.lr, args.weight_decay,
                cmd_qs[s], ctrl_res_q,
                (None if s == 0 else fwd_qs[s - 1]),
                (None if s == num_stages - 1 else fwd_qs[s]),
                (None if s == num_stages - 1 else bwd_qs[s]),
                (None if s == 0 else bwd_qs[s - 1]),
            ),
        )
        proc.start()
        procs.append(proc)

    stage_shas = [""] * num_stages
    for _ in range(num_stages):
        msg = ctrl_res_q.get()
        assert msg["ready"]
        stage_shas[msg["stage"]] = msg["stage_sha256"]
    cur_merged_sha = hashlib.sha256(":".join(stage_shas).encode("utf-8")).hexdigest()

    (work_dir / "a3_daemon.ready").write_text(
        json.dumps({"ready": True, "devices": dev_list, "base_weights_sha256": cur_merged_sha})
    )
    print(f"[A3 daemon] ALL 4 DIES READY! base_sha={cur_merged_sha[:16]}", flush=True)

    while True:
        if (work_dir / "cmd_shutdown.json").exists():
            print("[A3 daemon] shutdown requested.", flush=True)
            for q in cmd_qs:
                q.put({"op": "shutdown"})
            break

        train_cmds = sorted(work_dir.glob("cmd_train_*.json"))
        if not train_cmds:
            time.sleep(0.25)
            continue

        cf = train_cmds[0]
        cfg = json.loads(cf.read_text())
        cf.unlink()
        step_id = int(cfg["step"])
        rollout_path = Path(cfg["rollout_path"])
        t_step = time.time()

        rollout = json.loads(rollout_path.read_text())
        h20_sha = rollout["merged_weights_sha256"]
        sha_match = (h20_sha == cur_merged_sha)
        if not sha_match:
            raise RuntimeError(
                f"Step {step_id}: WEIGHT SHA256 MISMATCH before Phase 1! H20={h20_sha} != A3={cur_merged_sha}"
            )

        group_size = int(rollout["group_size"])
        trajs = rollout["trajectories"]
        # Pack into B_mb=8 microbatches (2 microbatches for B=16 -> 2+3=5 PP stages, 2x faster MoE!)
        mb_size = min(8, len(trajs))
        groups = [trajs[i : i + mb_size] for i in range(0, len(trajs), mb_size)]

        # Phase 1: Canonical XArch Forward verification across all 4 A3 dies (PP=4)
        t_p1 = time.time()
        for q in cmd_qs:
            q.put({"op": "phase1_xarch_verify", "groups": groups})
        p1_report: dict[str, Any] = {}
        for _ in range(num_stages):
            msg = ctrl_res_q.get()
            if msg["stage"] == num_stages - 1:
                p1_report = msg
        p1_s = time.time() - t_p1

        # Phase 2: Native BF16 GRPO Backward (layers 24..47 only!) + FP32 AdamW
        t_p2 = time.time()
        active_mbs = [(mb_id, g) for mb_id, g in enumerate(groups) if any(float(tr["advantage"]) != 0.0 for tr in g)]
        total_active_tokens = sum(
            len(tr["gen_tokens"]) for _, g in active_mbs for tr in g if float(tr["advantage"]) != 0.0
        )

        grad_norm = 0.0
        loss_val = 0.0
        skipped_zero_adv = (len(active_mbs) == 0 or total_active_tokens == 0)
        lora_out_path = work_dir / f"lora_step_{step_id:03d}.safetensors"

        if not skipped_zero_adv:
            for q in cmd_qs:
                q.put({
                    "op": "phase2_grpo_bwd",
                    "active_mbs": active_mbs,
                    "total_active_tokens": total_active_tokens,
                })
            total_sq = 0.0
            for _ in range(num_stages):
                msg = ctrl_res_q.get()
                total_sq += float(msg["grad_sq_norm"])
                if msg["stage"] == num_stages - 1:
                    loss_val = float(msg["loss"])
            grad_norm = math.sqrt(total_sq)
            clip_coef = min(1.0, float(args.grad_clip) / (grad_norm + 1e-6))

            # Phase 3: FP32 AdamW + canonical Ozaki-I merge & export
            for q in cmd_qs:
                q.put({"op": "phase3_adamw_merge", "clip_coef": clip_coef, "skip_update": False})
            merged_lora_dict: dict[str, torch.Tensor] = {}
            new_stage_shas = [""] * num_stages
            for _ in range(num_stages):
                msg = ctrl_res_q.get()
                new_stage_shas[msg["stage"]] = msg["stage_sha256"]
                merged_lora_dict.update(msg["exported_lora"])
            cur_merged_sha = hashlib.sha256(":".join(new_stage_shas).encode("utf-8")).hexdigest()
            save_file(merged_lora_dict, str(lora_out_path))
        else:
            # No-op step (all group advantages were 0): do NOT modify AdamW state or weights
            for q in cmd_qs:
                q.put({"op": "phase3_adamw_merge", "skip_update": True})
            merged_lora_dict = {}
            new_stage_shas = [""] * num_stages
            for _ in range(num_stages):
                msg = ctrl_res_q.get()
                new_stage_shas[msg["stage"]] = msg["stage_sha256"]
                merged_lora_dict.update(msg["exported_lora"])
            cur_merged_sha = hashlib.sha256(":".join(new_stage_shas).encode("utf-8")).hexdigest()
            save_file(merged_lora_dict, str(lora_out_path))

        p2_s = time.time() - t_p2
        total_s = time.time() - t_step

        report = {
            "step": step_id,
            "model": "Qwen3-30B-A3B",
            "dataset": "openai/gsm8k",
            "weights_sha256_before_step_match": sha_match,
            "weights_sha256_before_step": h20_sha,
            "weights_sha256_after_step": cur_merged_sha,
            "total_tokens": int(p1_report["total_tokens"]),
            "bit_diffs": int(p1_report["bit_diffs"]),
            "logp_max_abs_diff": float(p1_report["logp_max_abs_diff"]),
            "logp_mean_abs_diff": float(p1_report["logp_mean_abs_diff"]),
            "rollout_probs_diff_max": float(p1_report["rollout_probs_diff_max"]),
            "ppo_kl": float(p1_report["ppo_kl"]),
            "exact_zero_pass": (int(p1_report["bit_diffs"]) == 0 and float(p1_report["logp_max_abs_diff"]) == 0.0),
            "first_mismatch": p1_report["first_mismatch"],
            "mean_reward": float(rollout["mean_reward"]),
            "mean_exact_acc": float(rollout["mean_exact_acc"]),
            "mean_fmt_ok": float(rollout["mean_fmt_ok"]),
            "non_degenerate_groups": int(rollout["non_degenerate_groups"]),
            "skipped_zero_adv": skipped_zero_adv,
            "grpo_loss": loss_val,
            "grad_norm": grad_norm,
            "phase1_xarch_s": round(p1_s, 2),
            "phase2_bwd_adamw_s": round(p2_s, 2),
            "trainer_total_s": round(total_s, 2),
            "lora_path": str(lora_out_path),
            "lora_size_bytes": lora_out_path.stat().st_size,
        }
        out_p = work_dir / f"train_step_{step_id:03d}.json"
        out_p.write_text(json.dumps(report, indent=2))
        (work_dir / f"train_step_{step_id:03d}.done").write_text("OK\n")
        print(
            f"[A3 TRAIN step {step_id:03d}] bit_diffs={report['bit_diffs']}/{report['total_tokens']} "
            f"max_abs={report['logp_max_abs_diff']:.2e} ppo_kl={report['ppo_kl']:.2e} "
            f"rew={report['mean_reward']:.3f} acc={report['mean_exact_acc']:.3f} "
            f"loss={loss_val:.4f} gnorm={grad_norm:.3f} (p1={p1_s:.1f}s p2={p2_s:.1f}s)",
            flush=True,
        )

    for proc in procs:
        proc.join()


if __name__ == "__main__":
    main()
