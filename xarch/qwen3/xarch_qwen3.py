"""Canonical Qwen3 & Qwen3-MoE Model Runner for H20 <-> Ascend A3 0-Bit-Diff Alignment.

Supports:
  - Qwen3ForCausalLM (e.g. Qwen3-0.6B, Dense BF16)
  - Qwen3MoeForCausalLM (e.g. Qwen3-30B-A3B, 128-expert top-8 MoE BF16)
  - Single-device (H20 1x GPU or A3 1x Die) AND 2-device PP=2 (A3 2x Dies for 30B-A3B)
  - mode='native' (standard PyTorch BF16 baseline) vs mode='xarch' (strict 0-bit-diff)
  - Autoregressive Rollout (Prefill + KV-cache Decode -> tokens + FP32 rollout logprobs)
  - Trainer Forward (Full-sequence teacher-forcing -> FP32 trainer logprobs + layer hashes)
  - RL Step: Native full-speed Backward + FP32 AdamW update on target layers + delta save/reload
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import xarch_ops as xo


def sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    if arr.dtype == torch.bfloat16:
        raw = arr.view(torch.uint16).numpy().tobytes()
    else:
        raw = arr.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


class CanonicalQwen3Model(nn.Module):
    """Unified Qwen3 / Qwen3-MoE implementation supporting native and xarch (0-bit-diff) modes."""

    def __init__(
        self,
        model_dir: str,
        devices: list[torch.device],
        mode: str = "xarch",
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.cfg = json.loads((self.model_dir / "config.json").read_text())
        self.model_type = self.cfg["model_type"]  # "qwen3" or "qwen3_moe"
        self.is_moe = self.model_type == "qwen3_moe"
        self.mode = mode  # "xarch" or "native"
        self.devices = devices

        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.hidden_size = int(self.cfg["hidden_size"])
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.num_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.rms_eps = float(self.cfg["rms_norm_eps"])
        self.rope_theta = float(self.cfg.get("rope_theta", 1000000.0))
        self.vocab_size = int(self.cfg["vocab_size"])
        self.tie_word_embeddings = bool(self.cfg.get("tie_word_embeddings", False))

        if self.is_moe:
            self.num_experts = int(self.cfg["num_experts"])
            self.num_experts_per_tok = int(self.cfg["num_experts_per_tok"])
            self.norm_topk_prob = bool(self.cfg.get("norm_topk_prob", True))
        else:
            self.num_experts = 0
            self.num_experts_per_tok = 0
            self.norm_topk_prob = False

        # Assign layers across devices (PP split if len(devices) > 1)
        self.layer_devices: list[torch.device] = []
        n_dev = len(devices)
        per_dev = (self.num_layers + n_dev - 1) // n_dev
        for i in range(self.num_layers):
            self.layer_devices.append(devices[min(i // per_dev, n_dev - 1)])
        self.embed_device = devices[0]
        self.head_device = devices[-1]

        # Build RoPE cache on CPU float64 -> float32 (one copy per unique device)
        cos_cpu, sin_cpu = xo.build_rope_cos_sin_f64(max_seq_len, self.head_dim, self.rope_theta)
        self.rope_cos: dict[torch.device, torch.Tensor] = {d: cos_cpu.to(d) for d in devices}
        self.rope_sin: dict[torch.device, torch.Tensor] = {d: sin_cpu.to(d) for d in devices}

        # Weight storage: flat dict of Parameter/Tensor keyed by HF safetensors name
        self.weights: dict[str, torch.Tensor] = {}
        self._load_weights()

    def _target_device_for_key(self, key: str) -> torch.device:
        if key == "model.embed_tokens.weight":
            return self.embed_device
        if key in ("model.norm.weight", "lm_head.weight"):
            return self.head_device
        if key.startswith("model.layers."):
            layer_idx = int(key.split(".")[2])
            return self.layer_devices[layer_idx]
        return self.embed_device

    def _load_weights(self) -> None:
        t0 = time.time()
        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.exists():
            idx = json.loads(index_path.read_text())
            shard_files = sorted(set(idx["weight_map"].values()))
        else:
            shard_files = ["model.safetensors"]

        for sf in shard_files:
            path = self.model_dir / sf
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    dev = self._target_device_for_key(k)
                    self.weights[k] = f.get_tensor(k).to(dtype=torch.bfloat16, device=dev)

        if "lm_head.weight" not in self.weights and self.tie_word_embeddings:
            self.weights["lm_head.weight"] = self.weights["model.embed_tokens.weight"].to(self.head_device)

        dt = time.time() - t0
        print(f"Loaded {len(self.weights)} tensors for {self.model_type} across {self.devices} in {dt:.1f}s")

    # ---- Primitive dispatchers (mode='xarch' vs mode='native') ----

    def _rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.mode == "xarch":
            return xo.rmsnorm_xarch(x, w, eps=self.rms_eps)
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.rms_eps) * w.to(torch.float32)
        return out.to(torch.bfloat16)

    def _linear(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        out_f32: bool = False,
        training_autograd: bool = False,
    ) -> torch.Tensor:
        if self.mode == "xarch":
            return xo.xarch_linear(x, w, out_f32=out_f32, training_autograd=training_autograd)
        y = F.linear(x, w)
        return y.to(torch.float32) if out_f32 else y

    def _rope(self, x: torch.Tensor, positions: torch.Tensor, dev: torch.device) -> torch.Tensor:
        cos = self.rope_cos[dev][positions]  # [S, D/2]
        sin = self.rope_sin[dev][positions]
        if self.mode == "xarch":
            return xo.apply_rope_neox_xarch(x, cos, sin)
        xf = x.to(torch.float32)
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(torch.bfloat16)

    def _attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_positions: torch.Tensor,
        k_positions: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "xarch":
            return xo.gqa_attention_xarch(q, k, v, q_positions=q_positions, k_positions=k_positions, causal=True)
        # Native baseline attention (standard BF16/FP32 PyTorch matmul + softmax)
        bsz, sq, hq, d = q.shape
        _, sk, hkv, _ = k.shape
        groups = hq // hkv
        k_exp = k.unsqueeze(3).expand(bsz, sk, hkv, groups, d).reshape(bsz, sk, hq, d)
        v_exp = v.unsqueeze(3).expand(bsz, sk, hkv, groups, d).reshape(bsz, sk, hq, d)
        qt = q.transpose(1, 2)
        kt = k_exp.transpose(1, 2)
        vt = v_exp.transpose(1, 2)
        scale = 1.0 / math.sqrt(float(d))
        scores = torch.matmul(qt, kt.transpose(-1, -2)).to(torch.float32) * scale
        mask = k_positions.view(1, 1, 1, sk) <= q_positions.view(1, 1, sq, 1)
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16)
        out = torch.matmul(probs, vt)
        return out.transpose(1, 2).contiguous()

    def _swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.mode == "xarch":
            return xo.swiglu_xarch(gate, up)
        return (F.silu(gate.to(torch.float32)) * up.to(torch.float32)).to(torch.bfloat16)

    def _moe_layer(
        self,
        layer_idx: int,
        h_norm: torch.Tensor,
        training_autograd: bool = False,
    ) -> torch.Tensor:
        bsz, seqlen, dim = h_norm.shape
        x = h_norm.reshape(-1, dim)  # [T, D]
        num_tokens = x.shape[0]
        p = f"model.layers.{layer_idx}.mlp"

        router_w = self.weights[f"{p}.gate.weight"]
        router_logits = self._linear(x, router_w, out_f32=True, training_autograd=training_autograd)

        if self.mode == "xarch":
            topk_w, topk_idx = xo.moe_router_xarch(
                router_logits, top_k=self.num_experts_per_tok, norm_topk_prob=self.norm_topk_prob
            )
        else:
            probs = torch.softmax(router_logits, dim=-1)
            topk_w, topk_idx = torch.topk(probs, k=self.num_experts_per_tok, dim=-1)
            if self.norm_topk_prob:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        # Compute active experts grouped by expert_id (batch-invariant under Ozaki-I!).
        # Index routing on CPU from [T, top_k] once per layer to avoid ~90 NPU torch.where syncs/layer.
        slot_outputs = torch.zeros(
            (num_tokens, self.num_experts_per_tok, dim), dtype=torch.float32, device=x.device
        )
        topk_cpu = topk_idx.detach().cpu().tolist()
        expert_routes: dict[int, tuple[list[int], list[int]]] = {}
        for t_i, row in enumerate(topk_cpu):
            for s_i, eid in enumerate(row):
                if eid not in expert_routes:
                    expert_routes[eid] = ([], [])
                expert_routes[eid][0].append(t_i)
                expert_routes[eid][1].append(s_i)
        for eid, (tok_list, slot_list) in expert_routes.items():
            tok_ids = torch.tensor(tok_list, dtype=torch.long, device=x.device)
            slot_ids = torch.tensor(slot_list, dtype=torch.long, device=x.device)
            xe = x[tok_ids]  # [n_e, D]
            w_gate = self.weights[f"{p}.experts.{eid}.gate_proj.weight"]
            w_up = self.weights[f"{p}.experts.{eid}.up_proj.weight"]
            w_down = self.weights[f"{p}.experts.{eid}.down_proj.weight"]
            g = self._linear(xe, w_gate, out_f32=False, training_autograd=training_autograd)
            u = self._linear(xe, w_up, out_f32=False, training_autograd=training_autograd)
            act = self._swiglu(g, u)
            out_e = self._linear(act, w_down, out_f32=True, training_autograd=training_autograd)
            slot_outputs[tok_ids, slot_ids] = out_e

        # Fixed ascending slot combine: k = 0, 1, ..., top_k - 1 in FP32
        acc = slot_outputs[:, 0, :] * topk_w[:, 0:1]
        for k in range(1, self.num_experts_per_tok):
            acc = acc + (slot_outputs[:, k, :] * topk_w[:, k : k + 1])

        return acc.to(torch.bfloat16).reshape(bsz, seqlen, dim)

    def forward_step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        record_layer_hashes: bool = False,
        training_autograd: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None, dict[str, str]]:
        """Forward pass for either full-sequence prefill/trainer OR decode with KV cache.

        input_ids: [B, Sq] int64
        positions: [Sq] int32 (0-based token positions)
        Returns: (logits_f32 [B, Sq, V], new_kv_cache, layer_hashes)
        """
        bsz, sq = input_ids.shape
        layer_hashes: dict[str, str] = {}
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if kv_cache is not None else None

        h = F.embedding(input_ids.to(self.embed_device), self.weights["model.embed_tokens.weight"])
        if record_layer_hashes:
            layer_hashes["embed"] = sha256_tensor(h)

        for i in range(self.num_layers):
            dev = self.layer_devices[i]
            if h.device != dev:
                h = h.to(dev)
            pos_d = positions.to(dev)
            p = f"model.layers.{i}"

            residual = h
            h_norm = self._rmsnorm(h, self.weights[f"{p}.input_layernorm.weight"])

            # QKV projections
            q = self._linear(h_norm, self.weights[f"{p}.self_attn.q_proj.weight"], training_autograd=training_autograd)
            k = self._linear(h_norm, self.weights[f"{p}.self_attn.k_proj.weight"], training_autograd=training_autograd)
            v = self._linear(h_norm, self.weights[f"{p}.self_attn.v_proj.weight"], training_autograd=training_autograd)

            q = q.view(bsz, sq, self.num_heads, self.head_dim)
            k = k.view(bsz, sq, self.num_kv_heads, self.head_dim)
            v = v.view(bsz, sq, self.num_kv_heads, self.head_dim)

            # QK-RMSNorm (Qwen3 specific)
            q = self._rmsnorm(q, self.weights[f"{p}.self_attn.q_norm.weight"])
            k = self._rmsnorm(k, self.weights[f"{p}.self_attn.k_norm.weight"])

            # RoPE
            q = self._rope(q, pos_d, dev)
            k = self._rope(k, pos_d, dev)

            # KV cache update
            if kv_cache is not None:
                prev = kv_cache[i]
                if prev is not None:
                    k_full = torch.cat([prev[0], k], dim=1)
                    v_full = torch.cat([prev[1], v], dim=1)
                else:
                    k_full, v_full = k, v
                new_kv.append((k_full, v_full))
                k_positions = torch.arange(k_full.shape[1], device=dev, dtype=torch.int32)
            else:
                k_full, v_full = k, v
                k_positions = pos_d

            attn_out = self._attention(q, k_full, v_full, q_positions=pos_d, k_positions=k_positions)
            o = self._linear(
                attn_out.reshape(bsz, sq, self.num_heads * self.head_dim),
                self.weights[f"{p}.self_attn.o_proj.weight"],
                training_autograd=training_autograd,
            )
            h = residual + o

            # MLP / MoE
            residual = h
            h_norm = self._rmsnorm(h, self.weights[f"{p}.post_attention_layernorm.weight"])
            if self.is_moe:
                mlp_out = self._moe_layer(i, h_norm, training_autograd=training_autograd)
            else:
                gate = self._linear(h_norm, self.weights[f"{p}.mlp.gate_proj.weight"], training_autograd=training_autograd)
                up = self._linear(h_norm, self.weights[f"{p}.mlp.up_proj.weight"], training_autograd=training_autograd)
                act = self._swiglu(gate, up)
                mlp_out = self._linear(act, self.weights[f"{p}.mlp.down_proj.weight"], training_autograd=training_autograd)
            h = residual + mlp_out

            if record_layer_hashes:
                layer_hashes[f"layer_{i:02d}"] = sha256_tensor(h)

        if h.device != self.head_device:
            h = h.to(self.head_device)
        h = self._rmsnorm(h, self.weights["model.norm.weight"])
        if record_layer_hashes:
            layer_hashes["final_norm"] = sha256_tensor(h)

        logits_f32 = self._linear(
            h, self.weights["lm_head.weight"], out_f32=True, training_autograd=training_autograd
        )
        if record_layer_hashes:
            layer_hashes["logits_f32"] = sha256_tensor(logits_f32)
        return logits_f32, new_kv, layer_hashes

    def log_softmax(self, logits_f32: torch.Tensor) -> torch.Tensor:
        if self.mode == "xarch":
            return xo.log_softmax_xarch(logits_f32, dim=-1)
        return F.log_softmax(logits_f32, dim=-1)

    @torch.no_grad()
    def rollout_generate(
        self,
        prompt_ids_list: list[list[int]],
        max_new_tokens: int = 32,
        record_layer_hashes: bool = False,
    ) -> list[dict[str, Any]]:
        """Autoregressive greedy rollout (Prefill + KV-cache Decode), returning token IDs + FP32 rollout logprobs."""
        results = []
        for idx, prompt_ids in enumerate(prompt_ids_list):
            p_len = len(prompt_ids)
            inp = torch.tensor([prompt_ids], dtype=torch.long)
            pos = torch.arange(p_len, dtype=torch.int32)
            kv: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.num_layers

            logits, kv, pref_hashes = self.forward_step(
                inp, pos, kv_cache=kv, record_layer_hashes=(record_layer_hashes and idx == 0)
            )
            logprobs = self.log_softmax(logits[:, -1, :])  # [1, V] fp32
            # Deterministic greedy argmax (smallest token id wins exact ties)
            next_tok = int(torch.argmax(logprobs[0]).item())
            next_lp = float(logprobs[0, next_tok].item())
            next_lp_u32 = int(logprobs[0, next_tok].view(torch.int32).item()) & 0xFFFFFFFF

            gen_tokens = [next_tok]
            gen_logprobs = [next_lp]
            gen_logprobs_u32 = [next_lp_u32]

            for step in range(1, max_new_tokens):
                cur_inp = torch.tensor([[next_tok]], dtype=torch.long)
                cur_pos = torch.tensor([p_len + step - 1], dtype=torch.int32)
                logits, kv, _ = self.forward_step(cur_inp, cur_pos, kv_cache=kv, record_layer_hashes=False)
                logprobs = self.log_softmax(logits[:, -1, :])
                next_tok = int(torch.argmax(logprobs[0]).item())
                next_lp = float(logprobs[0, next_tok].item())
                next_lp_u32 = int(logprobs[0, next_tok].view(torch.int32).item()) & 0xFFFFFFFF
                gen_tokens.append(next_tok)
                gen_logprobs.append(next_lp)
                gen_logprobs_u32.append(next_lp_u32)

            results.append({
                "prompt_ids": prompt_ids,
                "gen_tokens": gen_tokens,
                "rollout_logprobs": gen_logprobs,
                "rollout_logprobs_u32": gen_logprobs_u32,
                "prefill_layer_hashes": pref_hashes if (record_layer_hashes and idx == 0) else {},
            })
        return results

    @torch.no_grad()
    def trainer_score_trajectories(
        self,
        trajectories: list[dict[str, Any]],
        record_layer_hashes: bool = False,
    ) -> list[dict[str, Any]]:
        """Full-sequence teacher-forcing trainer forward on [prompt + response[:-1]], scoring response tokens."""
        scored = []
        for idx, traj in enumerate(trajectories):
            prompt_ids = traj["prompt_ids"]
            gen_tokens = traj["gen_tokens"]
            p_len = len(prompt_ids)
            full_ids = prompt_ids + gen_tokens[:-1]  # length = p_len + len(gen) - 1
            inp = torch.tensor([full_ids], dtype=torch.long)
            pos = torch.arange(len(full_ids), dtype=torch.int32)

            logits, _, hashes = self.forward_step(
                inp, pos, kv_cache=None, record_layer_hashes=(record_layer_hashes and idx == 0)
            )
            # Slice logits at positions [p_len - 1 .. p_len + len(gen) - 2], which predict gen_tokens[0..end]
            resp_logits = logits[0, p_len - 1 :, :]  # [G, V] fp32
            resp_logprobs = self.log_softmax(resp_logits)  # [G, V] fp32

            tok_idx = torch.tensor(gen_tokens, dtype=torch.long, device=resp_logprobs.device)
            chosen_lp = resp_logprobs[torch.arange(len(gen_tokens), device=resp_logprobs.device), tok_idx]
            chosen_lp_cpu = chosen_lp.detach().cpu()
            u32_list = [int(v) & 0xFFFFFFFF for v in chosen_lp_cpu.view(torch.int32).tolist()]

            scored.append({
                "trainer_logprobs": chosen_lp_cpu.tolist(),
                "trainer_logprobs_u32": u32_list,
                "resp_logits_sha256": sha256_tensor(resp_logits),
                "resp_logprobs_sha256": sha256_tensor(resp_logprobs),
                "layer_hashes": hashes if (record_layer_hashes and idx == 0) else {},
            })
        return scored

    def rl_optimizer_step_and_export(
        self,
        trajectories: list[dict[str, Any]],
        delta_path: str,
        lr: float = 1e-4,
    ) -> dict[str, Any]:
        """Run a real RL policy-gradient Backward (native full-speed VJP) + FP32 AdamW step
        on representative layers, update weights in place, and export the updated weight delta.
        """
        last_l = self.num_layers - 1
        # Select representative trainable weights across the last transformer layer
        # (attention + MLP/MoE; compact ~14-40 MB so cross-cluster local relay takes ~1 min)
        target_keys = [
            f"model.layers.{last_l}.self_attn.q_proj.weight",
            f"model.layers.{last_l}.self_attn.k_proj.weight",
            f"model.layers.{last_l}.self_attn.v_proj.weight",
            f"model.layers.{last_l}.self_attn.o_proj.weight",
        ]
        if self.is_moe:
            target_keys.append(f"model.layers.{last_l}.mlp.gate.weight")
            # Also update top active experts from layer last_l (experts 0, 1, 2, 3)
            for eid in range(4):
                target_keys.append(f"model.layers.{last_l}.mlp.experts.{eid}.down_proj.weight")
        else:
            target_keys.append(f"model.layers.{last_l}.mlp.down_proj.weight")

        # Wrap target weights as trainable parameters (BF16 compute + FP32 master weights for AdamW)
        params: dict[str, nn.Parameter] = {}
        for k in target_keys:
            w = self.weights[k].detach().clone().requires_grad_(True)
            params[k] = nn.Parameter(w)
            self.weights[k] = params[k]

        # FP32 AdamW master weights
        master = {k: p.detach().to(torch.float32).clone() for k, p in params.items()}

        # Forward + Policy-Gradient loss on first trajectory (canonical forward, native full-speed backward!)
        traj = trajectories[0]
        prompt_ids = traj["prompt_ids"]
        gen_tokens = traj["gen_tokens"]
        p_len = len(prompt_ids)
        full_ids = prompt_ids + gen_tokens[:-1]
        inp = torch.tensor([full_ids], dtype=torch.long)
        pos = torch.arange(len(full_ids), dtype=torch.int32)

        logits, _, _ = self.forward_step(inp, pos, kv_cache=None, training_autograd=True)
        resp_logits = logits[0, p_len - 1 :, :]
        # Native log_softmax for differentiable RL PG loss (advantages = +1.0 for valid tokens)
        logp = F.log_softmax(resp_logits, dim=-1)
        tok_idx = torch.tensor(gen_tokens, dtype=torch.long, device=logp.device)
        chosen = logp[torch.arange(len(gen_tokens), device=logp.device), tok_idx]
        loss = -chosen.mean()
        loss.backward()

        # Single FP32 AdamW-style step (t=1, beta1=0.9, beta2=0.999, eps=1e-8)
        updated_tensors_cpu: dict[str, torch.Tensor] = {}
        weight_sha256: dict[str, str] = {}
        grad_norms: dict[str, float] = {}
        with torch.no_grad():
            for k, p in params.items():
                g = p.grad
                if g is None:
                    grad_norms[k] = 0.0
                    new_w = p.detach()
                else:
                    gf = g.to(torch.float32)
                    grad_norms[k] = float(gf.norm().item())
                    # AdamW t=1: m_hat = g, v_hat = g^2 -> step = lr * g / (|g| + eps)
                    m_f32 = master[k] - lr * (gf / (gf.abs() + 1e-8))
                    new_w = m_f32.to(torch.bfloat16)
                self.weights[k] = new_w.detach()
                updated_tensors_cpu[k] = new_w.detach().cpu().contiguous()
                weight_sha256[k] = sha256_tensor(self.weights[k])

        Path(delta_path).parent.mkdir(parents=True, exist_ok=True)
        save_file(updated_tensors_cpu, delta_path)
        return {
            "loss": float(loss.detach().cpu().item()),
            "grad_norms": grad_norms,
            "weight_sha256": weight_sha256,
            "delta_size_bytes": Path(delta_path).stat().st_size,
        }

    def reload_weight_delta(self, delta_path: str) -> dict[str, str]:
        """In-place reload of synced weights + device-side SHA-256 verification."""
        reloaded_sha: dict[str, str] = {}
        with safe_open(str(delta_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                dev = self._target_device_for_key(k)
                self.weights[k] = f.get_tensor(k).to(dtype=torch.bfloat16, device=dev)
                reloaded_sha[k] = sha256_tensor(self.weights[k])
        return reloaded_sha
