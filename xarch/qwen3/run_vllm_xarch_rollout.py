"""Real vLLM.LLM Rollout Engine hooked with xarch_ops (impl=vllm pattern).

Runs REAL vLLM (`vllm.LLM`, VLLM_ENABLE_V1_MULTIPROCESSING=0, enforce_eager=True)
on NVIDIA H20, patching Qwen3ForCausalLM / Qwen3MoeForCausalLM + Sampler.compute_logprobs
to execute the canonical xarch_ops forward contract through vLLM's real Scheduler,
PagedAttention KV-cache manager, and Sampler, then dumps the trajectories & exact
vLLM-reported FP32 logprobs for bit-exact verification against Ascend A3 Trainer!
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import xarch_ops as xo
from vllm import LLM, SamplingParams
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.qwen3 import Qwen3Attention, Qwen3DecoderLayer, Qwen3ForCausalLM, Qwen3MLP
from vllm.model_executor.models.qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeDecoderLayer,
    Qwen3MoeForCausalLM,
    Qwen3MoeSparseMoeBlock,
)
from vllm.v1.sample.sampler import Sampler

DEFAULT_PROMPTS = [
    "Solve step by step: What is 17 * 23 + 45?",
    "The capital of France is",
    "Write a Python function to compute the nth Fibonacci number:",
    "Explain why exact integer arithmetic eliminates floating-point rounding drift across GPUs and NPUs:",
]


def _float_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _install_vllm_xarch_hooks(
    rope_theta: float = 1000000.0,
    head_dim: int = 128,
    max_seq: int = 4096,
    moe_top_k: int = 8,
    moe_norm_topk: bool = True,
) -> None:
    """Monkeypatch vLLM Qwen3 / Qwen3Moe modules and Sampler.compute_logprobs to use xarch_ops."""
    rope_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def get_rope(dev: torch.device):
        if dev not in rope_cache:
            rope_cache[dev] = xo.build_rope_cos_sin_f64(max_seq, head_dim, rope_theta, device=dev)
        return rope_cache[dev]

    # 1. Patch both V1 Sampler.compute_logprobs AND V2 ModelRunner logprob.compute_token_logprobs
    @staticmethod
    def _xarch_compute_logprobs(logits: torch.Tensor) -> torch.Tensor:
        return xo.log_softmax_xarch(logits.to(torch.float32), dim=-1)

    Sampler.compute_logprobs = _xarch_compute_logprobs

    try:
        from vllm.v1.worker.gpu.sample import logprob as v2_logprob_mod

        def _xarch_compute_token_logprobs(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
            lp = xo.log_softmax_xarch(logits.to(torch.float32), dim=-1)
            return torch.gather(lp, dim=-1, index=token_ids.to(torch.int64))

        v2_logprob_mod.compute_token_logprobs = _xarch_compute_token_logprobs
    except Exception as e:
        print(f"Note: v2_logprob_mod patch skipped ({e})")

    # Helper to run canonical paged-KV GQA attention inside vLLM v1 forward_context
    def _paged_gqa_xarch(attn_mod, q_3d: torch.Tensor, k_3d: torch.Tensor, v_3d: torch.Tensor) -> torch.Tensor:
        """q_3d: [T, Hq, D], k_3d/v_3d: [T, Hkv, D]. Reads/writes vLLM's real paged kv_cache!"""
        fc = get_forward_context()
        layer_name = attn_mod.layer_name
        attn_meta = fc.attn_metadata
        if isinstance(attn_meta, dict):
            attn_meta = attn_meta.get(layer_name, next(iter(attn_meta.values())))

        if attn_meta is None:
            # Dummy warmup / profile run before KV cache is allocated
            return torch.zeros_like(q_3d)

        raw_kv = attn_mod.kv_cache
        if isinstance(raw_kv, (list, tuple)):
            if len(raw_kv) == 1:
                raw_kv = raw_kv[0]
            elif len(raw_kv) == 2 and raw_kv[0].ndim == 4:
                k_cache, v_cache = raw_kv[0], raw_kv[1]
                raw_kv = None
            else:
                raw_kv = raw_kv[0]
        if raw_kv is not None:
            if raw_kv.numel() == 0:
                return torch.zeros_like(q_3d)
            if raw_kv.ndim == 5 and raw_kv.shape[0] == 2:
                k_cache, v_cache = raw_kv[0], raw_kv[1]
            elif raw_kv.ndim == 5 and raw_kv.shape[1] == 2:
                k_cache, v_cache = raw_kv[:, 0], raw_kv[:, 1]
            elif raw_kv.ndim == 4 and raw_kv.shape[-1] == 2 * q_3d.shape[-1]:
                # LBNHC layout: [num_blocks, num_kv_heads, block_size, 2 * head_dim]
                d_h = q_3d.shape[-1]
                k_cache = raw_kv[..., :d_h].transpose(1, 2)  # [num_blocks, block_size, hkv, d]
                v_cache = raw_kv[..., d_h:].transpose(1, 2)
            else:
                raise RuntimeError(f"Unexpected kv_cache shape: {tuple(raw_kv.shape)}")
        if k_cache.numel() == 0:
            return torch.zeros_like(q_3d)
        # k_cache, v_cache: [num_blocks, block_size, num_kv_heads, head_dim] (possibly non-contiguous)
        num_blocks, block_size, hkv, d = k_cache.shape

        sm_ctx = getattr(fc, "slot_mapping", None)
        if isinstance(sm_ctx, dict):
            slot_mapping = sm_ctx.get(layer_name, next(iter(sm_ctx.values())))
        elif hasattr(attn_meta, "slot_mapping"):
            slot_mapping = attn_meta.slot_mapping
        else:
            slot_mapping = sm_ctx
        if slot_mapping is None:
            return torch.zeros_like(q_3d)
        num_tokens = q_3d.shape[0]
        valid_slots = slot_mapping[:num_tokens]
        mask = valid_slots >= 0
        if mask.any():
            slots_m = valid_slots[mask].to(torch.long)
            blk_ids = slots_m // block_size
            blk_offs = slots_m % block_size
            k_cache[blk_ids, blk_offs] = k_3d[mask]
            v_cache[blk_ids, blk_offs] = v_3d[mask]

        q_start = attn_meta.query_start_loc.tolist()
        seq_lens = attn_meta.seq_lens.tolist()
        block_table = attn_meta.block_table
        num_reqs = len(seq_lens)

        out = torch.empty_like(q_3d)
        for r in range(num_reqs):
            qs = q_start[r]
            qe = q_start[r + 1]
            q_len = qe - qs
            if q_len <= 0:
                continue
            sk = seq_lens[r]
            # Gather K, V for this request from vLLM's paged block_table
            n_blk = (sk + block_size - 1) // block_size
            blks = block_table[r, :n_blk]
            kr = k_cache[blks].reshape(n_blk * block_size, hkv, d)[:sk]
            vr = v_cache[blks].reshape(n_blk * block_size, hkv, d)[:sk]
            qr = q_3d[qs:qe]  # [q_len, Hq, D]

            q_pos = torch.arange(sk - q_len, sk, device=q_3d.device, dtype=torch.int32)
            k_pos = torch.arange(0, sk, device=q_3d.device, dtype=torch.int32)
            ar = xo.gqa_attention_xarch(
                qr.unsqueeze(0), kr.unsqueeze(0), vr.unsqueeze(0),
                q_positions=q_pos, k_positions=k_pos, causal=True,
            ).squeeze(0)
            out[qs:qe] = ar
        return out

    # 2. Patch Qwen3Attention.forward
    def _qwen3_attn_forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        w_qkv = self.qkv_proj.weight
        w_q, w_k, w_v = w_qkv.split([self.q_size, self.kv_size, self.kv_size], dim=0)
        q = xo.ozaki_matmul_bf16(hidden_states, w_q, out_dtype=torch.bfloat16)
        k = xo.ozaki_matmul_bf16(hidden_states, w_k, out_dtype=torch.bfloat16)
        v = xo.ozaki_matmul_bf16(hidden_states, w_v, out_dtype=torch.bfloat16)

        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        q = xo.rmsnorm_xarch(q, self.q_norm.weight, eps=self.q_norm.variance_epsilon)
        k = xo.rmsnorm_xarch(k, self.k_norm.weight, eps=self.k_norm.variance_epsilon)

        cos_t, sin_t = get_rope(q.device)
        pos_i = positions.to(torch.long)
        q = xo.apply_rope_neox_xarch(q, cos_t[pos_i], sin_t[pos_i])
        k = xo.apply_rope_neox_xarch(k, cos_t[pos_i], sin_t[pos_i])

        attn_out = _paged_gqa_xarch(self.attn, q, k, v)
        attn_out = attn_out.reshape(-1, self.num_heads * self.head_dim)
        return xo.ozaki_matmul_bf16(attn_out, self.o_proj.weight, out_dtype=torch.bfloat16)

    # 3. Patch Qwen3MLP.forward
    def _qwen3_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        w_gu = self.gate_up_proj.weight
        inter = w_gu.shape[0] // 2
        w_gate, w_up = w_gu[:inter], w_gu[inter:]
        g = xo.ozaki_matmul_bf16(x, w_gate, out_dtype=torch.bfloat16)
        u = xo.ozaki_matmul_bf16(x, w_up, out_dtype=torch.bfloat16)
        act = xo.swiglu_xarch(g, u)
        return xo.ozaki_matmul_bf16(act, self.down_proj.weight, out_dtype=torch.bfloat16)

    # 4. Patch Qwen3DecoderLayer.forward (avoid fused residual_rms_norm rounding diffs)
    def _qwen3_layer_forward(self, positions, hidden_states, residual):
        if residual is None:
            residual = hidden_states
        else:
            residual = residual + hidden_states
        h_norm = xo.rmsnorm_xarch(residual, self.input_layernorm.weight, eps=self.input_layernorm.variance_epsilon)
        attn_out = self.self_attn(positions=positions, hidden_states=h_norm)
        residual = residual + attn_out
        h_norm = xo.rmsnorm_xarch(residual, self.post_attention_layernorm.weight, eps=self.post_attention_layernorm.variance_epsilon)
        mlp_out = self.mlp(h_norm)
        return mlp_out, residual

    # 5. Patch Qwen3ForCausalLM.forward (final norm) & compute_logits (Ozaki FP32 lm_head!)
    orig_qwen3_model_forward = None
    from vllm.model_executor.models.qwen2 import Qwen2Model

    def _qwen2_model_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states, residual = layer(positions, hidden_states, residual)
        residual = residual + hidden_states
        return xo.rmsnorm_xarch(residual, self.norm.weight, eps=self.norm.variance_epsilon)

    def _qwen3_compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return xo.ozaki_matmul_bf16(hidden_states, self.lm_head.weight, out_dtype=torch.float32)

    Qwen3Attention.forward = _qwen3_attn_forward
    Qwen3MLP.forward = _qwen3_mlp_forward
    Qwen3DecoderLayer.forward = _qwen3_layer_forward
    Qwen2Model.forward = _qwen2_model_forward
    Qwen3ForCausalLM.compute_logits = _qwen3_compute_logits

    # 6. Also patch Qwen3MoeAttention / DecoderLayer / SparseMoeBlock / Model / ForCausalLM
    Qwen3MoeAttention.forward = _qwen3_attn_forward
    Qwen3MoeDecoderLayer.forward = _qwen3_layer_forward
    Qwen3MoeForCausalLM.compute_logits = _qwen3_compute_logits

    from vllm.model_executor.models.qwen3_moe import Qwen3MoeModel

    def _qwen3_moe_model_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None
        for layer in self.layers[self.start_layer : self.end_layer]:
            hidden_states, residual = layer(positions, hidden_states, residual)
        residual = residual + hidden_states
        return xo.rmsnorm_xarch(residual, self.norm.weight, eps=self.norm.variance_epsilon)

    def _qwen3_moe_block_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        fc = get_forward_context()
        if fc.attn_metadata is None:
            return torch.zeros_like(hidden_states)
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        num_tokens, dim = x.shape
        router_logits = xo.ozaki_matmul_bf16(x, self.gate.weight, out_dtype=torch.float32)
        top_k = moe_top_k
        norm_topk = moe_norm_topk
        topk_w, topk_idx = xo.moe_router_xarch(router_logits, top_k=top_k, norm_topk_prob=norm_topk)

        re = getattr(self.experts, "routed_experts", self.experts)
        w13 = re.w13_weight  # [E, 2*I, D]
        w2 = re.w2_weight    # [E, D, I]
        inter = w13.shape[1] // 2

        slot_outputs = torch.zeros((num_tokens, top_k, dim), dtype=torch.float32, device=x.device)
        for eid in torch.unique(topk_idx).tolist():
            tok_ids, slot_ids = torch.where(topk_idx == eid)
            xe = x[tok_ids]
            g = xo.ozaki_matmul_bf16(xe, w13[eid, :inter], out_dtype=torch.bfloat16)
            u = xo.ozaki_matmul_bf16(xe, w13[eid, inter:], out_dtype=torch.bfloat16)
            act = xo.swiglu_xarch(g, u)
            slot_outputs[tok_ids, slot_ids] = xo.ozaki_matmul_bf16(act, w2[eid], out_dtype=torch.float32)

        acc = slot_outputs[:, 0, :] * topk_w[:, 0:1]
        for k in range(1, top_k):
            acc = acc + (slot_outputs[:, k, :] * topk_w[:, k : k + 1])
        return acc.to(torch.bfloat16).reshape(orig_shape)

    Qwen3MoeModel.forward = _qwen3_moe_model_forward
    Qwen3MoeSparseMoeBlock.forward = _qwen3_moe_block_forward


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--num-prompts", type=int, default=4)
    p.add_argument("--gpu-mem-util", type=float, default=0.75)
    p.add_argument("--max-model-len", type=int, default=512)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    t0 = time.time()
    cfg = json.loads((Path(args.model_dir) / "config.json").read_text())
    _install_vllm_xarch_hooks(
        rope_theta=float(cfg.get("rope_theta", 1000000.0)),
        head_dim=int(cfg.get("head_dim", 128)),
        max_seq=args.max_model_len + 64,
        moe_top_k=int(cfg.get("num_experts_per_tok", 8)),
        moe_norm_topk=bool(cfg.get("norm_topk_prob", True)),
    )

    llm = LLM(
        model=args.model_dir,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=False,
        trust_remote_code=True,
    )

    prompts = DEFAULT_PROMPTS[: args.num_prompts]
    # Note: min_tokens=0, top_p=1.0, top_k=-1, min_p=0.0 per zero-mismatch-rl!
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        min_tokens=0,
        logprobs=1,
        ignore_eos=True,
    )
    outputs = llm.generate(prompts, sp)

    trajs = []
    for req_out, pr in zip(outputs, prompts):
        comp = req_out.outputs[0]
        gen_tokens = list(comp.token_ids)
        gen_lps = []
        gen_u32 = []
        for tok_id, lp_dict in zip(gen_tokens, comp.logprobs):
            lp_val = float(lp_dict[tok_id].logprob)
            gen_lps.append(lp_val)
            gen_u32.append(_float_to_u32(lp_val))
        trajs.append({
            "prompt_text": pr,
            "prompt_ids": list(req_out.prompt_token_ids),
            "gen_tokens": gen_tokens,
            "generated_text": comp.text,
            "rollout_logprobs": gen_lps,
            "rollout_logprobs_u32": gen_u32,
        })

    payload = {
        "phase": "vllm_rollout",
        "engine": "vllm.LLM (enforce_eager=True, PagedAttention KV, real Sampler)",
        "model_dir": args.model_dir,
        "mode": "xarch",
        "devices": ["cuda:0"],
        "trajectories": trajs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[REAL vLLM.LLM ROLLOUT DONE] elapsed={payload['elapsed_sec']}s")
    for i, tr in enumerate(trajs):
        print(f"  prompt[{i}]: {tr['prompt_text']!r} -> {tr['generated_text']!r} (lp[0]={tr['rollout_logprobs'][0]:.6f})")


if __name__ == "__main__":
    main()
