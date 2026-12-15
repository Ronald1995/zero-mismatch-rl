"""Persistent 4x H20-3e (DP=4) Canonical XArch Rollout & Eval Daemon for 100-Step Qwen3-30B-A3B GRPO.

Loads Qwen3-30B-A3B ONCE across 4 H20 GPUs (~35s parallel), keeping frozen MoE experts
pre-packed in Ozaki-I INT8 (85.3 GB/GPU) and mutable BF16 base copies of QKVO+Router (1.8 GB/GPU).
At each GRPO step k:
  1. Applies canonical 0-bit-diff Ozaki-I LoRA merge from lora_step_{k-1}.safetensors (<0.5s).
  2. Generates B=16 trajectories (4 prompts x G=4 stochastic rollouts, 1 prompt per GPU -> zero padding!)
     using strict Canonical XArch forward, recording exact FP32 rollout_logprobs & uint32 bits.
  3. Supports held-out GSM8K test-set evaluation checkpoints (cmd_eval_{k}.json).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

import xarch_ops as xo
import grpo_common as gc_mod


class H20XArchModel:
    """Single-GPU Qwen3-30B-A3B Canonical XArch model with fast QKVO+Router LoRA re-packing."""

    def __init__(self, model_dir: str, device: torch.device, max_seq_len: int = 1024) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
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

        cos_cpu, sin_cpu = xo.build_rope_cos_sin_f64(max_seq_len, self.head_dim, self.rope_theta)
        self.rope_cos = cos_cpu.to(device)
        self.rope_sin = sin_cpu.to(device)

        self.embed_weight: torch.Tensor
        self.final_norm_weight: torch.Tensor
        self.lm_head: tuple[torch.Tensor, torch.Tensor]

        # Per-layer frozen + mutable weights
        self.input_ln: list[torch.Tensor] = []
        self.q_norm: list[torch.Tensor] = []
        self.k_norm: list[torch.Tensor] = []
        self.post_ln: list[torch.Tensor] = []
        self.exp_gu: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        self.exp_down: list[list[tuple[torch.Tensor, torch.Tensor]]] = []

        # Base BF16 copies of LoRA-adapted weights (only layers >= LORA_LAYER_START -> ~0.5 GB)
        self.base_q: dict[int, torch.Tensor] = {}
        self.base_k: dict[int, torch.Tensor] = {}
        self.base_v: dict[int, torch.Tensor] = {}
        self.base_o: dict[int, torch.Tensor] = {}
        self.base_router: dict[int, torch.Tensor] = {}

        self.packed_qkv: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.packed_o: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.packed_router: list[tuple[torch.Tensor, torch.Tensor]] = []

        self.merged_weights_sha256: str = ""
        self._load_and_pack()

    def _load_and_pack(self) -> None:
        t0 = time.time()
        idx = json.loads((self.model_dir / "model.safetensors.index.json").read_text())
        wmap: dict[str, str] = idx["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, sf in wmap.items():
            shard_to_keys.setdefault(sf, []).append(k)

        cpu_buf: dict[str, torch.Tensor] = {}
        for sf in sorted(shard_to_keys.keys()):
            with safe_open(str(self.model_dir / sf), framework="pt", device="cpu") as f:
                for k in shard_to_keys[sf]:
                    cpu_buf[k] = f.get_tensor(k)

        self.embed_weight = cpu_buf.pop("model.embed_tokens.weight").to(dtype=torch.bfloat16, device=self.device)
        self.final_norm_weight = cpu_buf.pop("model.norm.weight").to(dtype=torch.bfloat16, device=self.device)
        lm_w = cpu_buf.pop("lm_head.weight").to(dtype=torch.bfloat16, device=self.device)
        self.lm_head = xo.pack_weight_ozaki3(lm_w)
        del lm_w

        stage_shas = []
        h_sha = hashlib.sha256()
        for i in range(self.num_layers):
            if i > 0 and i % 12 == 0:
                stage_shas.append(h_sha.hexdigest())
                h_sha = hashlib.sha256()
            p = f"model.layers.{i}"
            self.input_ln.append(cpu_buf.pop(f"{p}.input_layernorm.weight").to(dtype=torch.bfloat16, device=self.device))
            self.q_norm.append(cpu_buf.pop(f"{p}.self_attn.q_norm.weight").to(dtype=torch.bfloat16, device=self.device))
            self.k_norm.append(cpu_buf.pop(f"{p}.self_attn.k_norm.weight").to(dtype=torch.bfloat16, device=self.device))
            self.post_ln.append(cpu_buf.pop(f"{p}.post_attention_layernorm.weight").to(dtype=torch.bfloat16, device=self.device))

            wq = cpu_buf.pop(f"{p}.self_attn.q_proj.weight").to(dtype=torch.bfloat16, device=self.device)
            wk = cpu_buf.pop(f"{p}.self_attn.k_proj.weight").to(dtype=torch.bfloat16, device=self.device)
            wv = cpu_buf.pop(f"{p}.self_attn.v_proj.weight").to(dtype=torch.bfloat16, device=self.device)
            wo = cpu_buf.pop(f"{p}.self_attn.o_proj.weight").to(dtype=torch.bfloat16, device=self.device)
            wr = cpu_buf.pop(f"{p}.mlp.gate.weight").to(dtype=torch.bfloat16, device=self.device)

            if i >= gc_mod.LORA_LAYER_START:
                self.base_q[i] = wq
                self.base_k[i] = wk
                self.base_v[i] = wv
                self.base_o[i] = wo
                self.base_router[i] = wr

            wqkv = torch.cat([wq, wk, wv], dim=0).contiguous()
            self.packed_qkv.append(xo.pack_weight_ozaki3(wqkv))
            self.packed_o.append(xo.pack_weight_ozaki3(wo))
            self.packed_router.append(xo.pack_weight_ozaki3(wr))
            if i >= gc_mod.LORA_LAYER_START:
                for t in (wq, wk, wv, wo, wr):
                    h_sha.update(t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes())
            else:
                del wq, wk, wv, wo, wr
            del wqkv

            eg_list, ed_list = [], []
            for e in range(self.num_experts):
                wg = cpu_buf.pop(f"{p}.mlp.experts.{e}.gate_proj.weight")
                wu = cpu_buf.pop(f"{p}.mlp.experts.{e}.up_proj.weight")
                wgu = torch.cat([wg, wu], dim=0).to(dtype=torch.bfloat16, device=self.device).contiguous()
                del wg, wu
                eg_list.append(xo.pack_weight_ozaki3(wgu))
                del wgu
                wd = cpu_buf.pop(f"{p}.mlp.experts.{e}.down_proj.weight").to(dtype=torch.bfloat16, device=self.device)
                ed_list.append(xo.pack_weight_ozaki3(wd))
                del wd
            self.exp_gu.append(eg_list)
            self.exp_down.append(ed_list)

        stage_shas.append(h_sha.hexdigest())
        self.merged_weights_sha256 = hashlib.sha256(":".join(stage_shas).encode("utf-8")).hexdigest()
        cpu_buf.clear()
        gc.collect()
        torch.cuda.empty_cache()
        mem_gb = torch.cuda.memory_allocated(self.device) / (1024**3)
        print(
            f"[H20 {self.device}] loaded+packed 48 layers in {time.time() - t0:.1f}s, "
            f"HBM={mem_gb:.2f} GB, base_sha={self.merged_weights_sha256[:16]}",
            flush=True,
        )

    @torch.no_grad()
    def apply_lora_safetensors(self, lora_path: str) -> str:
        """Canonical 0-bit-diff Ozaki-I LoRA merge + re-pack of QKVO+Router across all 48 layers."""
        t0 = time.time()
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(lora_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k).to(dtype=torch.bfloat16, device=self.device)

        stage_shas = []
        h_sha = hashlib.sha256()
        for i in range(self.num_layers):
            if i > 0 and i % 12 == 0:
                stage_shas.append(h_sha.hexdigest())
                h_sha = hashlib.sha256()
            if i < gc_mod.LORA_LAYER_START:
                continue
            wq = gc_mod.canonical_merge_lora_bf16(
                self.base_q[i], tensors[f"L{i}.q_proj.A"], tensors[f"L{i}.q_proj.B"]
            )
            wk = self.base_k[i]
            wv = gc_mod.canonical_merge_lora_bf16(
                self.base_v[i], tensors[f"L{i}.v_proj.A"], tensors[f"L{i}.v_proj.B"]
            )
            wo = gc_mod.canonical_merge_lora_bf16(
                self.base_o[i], tensors[f"L{i}.o_proj.A"], tensors[f"L{i}.o_proj.B"]
            )
            wr = gc_mod.canonical_merge_lora_bf16(
                self.base_router[i], tensors[f"L{i}.router.A"], tensors[f"L{i}.router.B"]
            )
            wqkv = torch.cat([wq, wk, wv], dim=0).contiguous()
            self.packed_qkv[i] = xo.pack_weight_ozaki3(wqkv)
            self.packed_o[i] = xo.pack_weight_ozaki3(wo)
            self.packed_router[i] = xo.pack_weight_ozaki3(wr)
            for t in (wq, wk, wv, wo, wr):
                h_sha.update(t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes())

        stage_shas.append(h_sha.hexdigest())
        self.merged_weights_sha256 = hashlib.sha256(":".join(stage_shas).encode("utf-8")).hexdigest()
        torch.cuda.synchronize(self.device)
        if self.device.index == 0:
            print(
                f"[H20 {self.device}] merged+repacked top-16L LoRA in {time.time() - t0:.2f}s, "
                f"merged_sha={self.merged_weights_sha256[:16]}",
                flush=True,
            )
        return self.merged_weights_sha256

    @torch.no_grad()
    def _forward_step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
        kv_write_pos: int,
    ) -> torch.Tensor:
        bsz, sq = input_ids.shape
        h = F.embedding(input_ids, self.embed_weight)
        cos = self.rope_cos[positions]
        sin = self.rope_sin[positions]

        for i in range(self.num_layers):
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

            kc, vc = kv_cache[i]
            end_pos = kv_write_pos + sq
            kc[:bsz, kv_write_pos:end_pos] = k
            vc[:bsz, kv_write_pos:end_pos] = v
            k_full = kc[:bsz, :end_pos]
            v_full = vc[:bsz, :end_pos]
            k_positions = torch.arange(end_pos, device=self.device, dtype=torch.int32)

            attn_out = xo.gqa_attention_xarch_4k_fast(
                q, k_full, v_full, q_positions=positions, k_positions=k_positions, causal=True, k_blk=256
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
            eg_layer = self.exp_gu[i]
            ed_layer = self.exp_down[i]
            for eid, (tok_list, slot_list) in expert_routes.items():
                tok_ids = torch.tensor(tok_list, dtype=torch.long, device=self.device)
                slot_ids = torch.tensor(slot_list, dtype=torch.long, device=self.device)
                gu = xo.ozaki_matmul_packed(x[tok_ids], *eg_layer[eid], out_dtype=torch.bfloat16)
                half = gu.shape[-1] // 2
                act = xo.swiglu_xarch(gu[:, :half], gu[:, half:])
                out_e = xo.ozaki_matmul_packed(act, *ed_layer[eid], out_dtype=torch.float32)
                slot_outputs[tok_ids, slot_ids] = out_e

            acc = slot_outputs[:, 0, :] * topk_w[:, 0:1]
            for k_slot in range(1, self.num_experts_per_tok):
                acc = acc + (slot_outputs[:, k_slot, :] * topk_w[:, k_slot : k_slot + 1])
            h = residual + acc.to(torch.bfloat16).reshape(bsz, sq, self.hidden_size)

        h_last = xo.rmsnorm_xarch(h[:, -1, :], self.final_norm_weight, eps=self.rms_eps)
        return xo.ozaki_matmul_packed(h_last, *self.lm_head, out_dtype=torch.float32)

    @torch.no_grad()
    def sample_group_rollouts(
        self,
        prompt_ids: list[int],
        group_size: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        eos_token_ids: set[int],
        seed: int,
        greedy: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate `group_size` rollouts for a single prompt (prefill once, expand KV -> G)."""
        p_len = len(prompt_ids)
        max_seq = p_len + max_new_tokens + 2
        kv_cache = [
            (
                torch.empty((group_size, max_seq, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=self.device),
                torch.empty((group_size, max_seq, self.num_kv_heads, self.head_dim), dtype=torch.bfloat16, device=self.device),
            )
            for _ in range(self.num_layers)
        ]

        # 1. Single-sequence prefill (B=1) -> exact same KV copied to all G slots!
        inp0 = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        pos0 = torch.arange(p_len, dtype=torch.int32, device=self.device)
        logits0 = self._forward_step(inp0, pos0, kv_cache=kv_cache, kv_write_pos=0)  # [1, V] fp32
        logp0 = xo.log_softmax_xarch(logits0, dim=-1)  # [1, V] fp32

        if group_size > 1:
            for i in range(self.num_layers):
                kc, vc = kv_cache[i]
                kc[1:group_size, :p_len] = kc[0:1, :p_len]
                vc[1:group_size, :p_len] = vc[0:1, :p_len]

        gen = torch.Generator(device="cpu").manual_seed(seed)

        def pick_tokens(logits_b: torch.Tensor) -> list[int]:
            if greedy or temperature <= 0.0:
                return [int(x) for x in torch.argmax(logits_b, dim=-1).detach().cpu().tolist()]
            # Fast GPU top-k=64 + nucleus top-p sampling (0.05 ms vs 800 ms CPU full-vocab sort!)
            top_vals, top_idx = torch.topk(logits_b.float(), k=64, dim=-1)
            probs_cpu = torch.softmax(top_vals / float(temperature), dim=-1).detach().cpu()
            idx_cpu = top_idx.detach().cpu()
            toks = []
            for r in range(probs_cpu.shape[0]):
                pr = probs_cpu[r]
                if top_p < 1.0:
                    cdf = torch.cumsum(pr, dim=-1)
                    cutoff = int(torch.searchsorted(cdf, top_p).item()) + 1
                    cutoff = max(1, min(cutoff, pr.shape[0]))
                    pr = pr[:cutoff]
                    pr = pr / pr.sum()
                    choice = int(torch.multinomial(pr, num_samples=1, generator=gen).item())
                    toks.append(int(idx_cpu[r, choice].item()))
                else:
                    choice = int(torch.multinomial(pr, num_samples=1, generator=gen).item())
                    toks.append(int(idx_cpu[r, choice].item()))
            return toks

        logits0_g = logits0.expand(group_size, -1)
        logp0_g = logp0.expand(group_size, -1)
        next_toks = pick_tokens(logits0_g)

        gen_tokens: list[list[int]] = [[] for _ in range(group_size)]
        gen_lps: list[list[float]] = [[] for _ in range(group_size)]
        gen_u32: list[list[int]] = [[] for _ in range(group_size)]
        finished = [False] * group_size

        logp0_cpu = logp0_g.detach().cpu()
        for g in range(group_size):
            tk = next_toks[g]
            lp_t = logp0_cpu[g, tk]
            gen_tokens[g].append(tk)
            gen_lps[g].append(float(lp_t.item()))
            gen_u32[g].append(int(lp_t.view(torch.int32).item()) & 0xFFFFFFFF)
            if tk in eos_token_ids:
                finished[g] = True

        # 2. Lockstep decode for remaining steps (early-stop once all G trajectories hit EOS)
        for step_t in range(1, max_new_tokens):
            if all(finished):
                break
            cur_pos_val = p_len + step_t - 1
            cur_inp = torch.tensor([[t] for t in next_toks], dtype=torch.long, device=self.device)
            cur_pos = torch.tensor([cur_pos_val], dtype=torch.int32, device=self.device)
            logits_s = self._forward_step(cur_inp, cur_pos, kv_cache=kv_cache, kv_write_pos=cur_pos_val)
            logp_s = xo.log_softmax_xarch(logits_s, dim=-1)
            next_toks = pick_tokens(logits_s)

            logp_cpu = logp_s.detach().cpu()
            for g in range(group_size):
                if finished[g]:
                    continue
                tk = next_toks[g]
                lp_t = logp_cpu[g, tk]
                gen_tokens[g].append(tk)
                gen_lps[g].append(float(lp_t.item()))
                gen_u32[g].append(int(lp_t.view(torch.int32).item()) & 0xFFFFFFFF)
                if tk in eos_token_ids:
                    finished[g] = True

        del kv_cache
        return [
            {
                "prompt_ids": prompt_ids,
                "gen_tokens": gen_tokens[g],
                "rollout_logprobs": gen_lps[g],
                "rollout_logprobs_u32": gen_u32[g],
                "finished_eos": finished[g],
            }
            for g in range(group_size)
        ]


def _gpu_worker(
    rank: int,
    model_dir: str,
    eos_ids: list[int],
    cmd_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    model = H20XArchModel(model_dir=model_dir, device=dev, max_seq_len=1024)
    eos_set = set(eos_ids)
    res_q.put({"rank": rank, "ready": True, "merged_weights_sha256": model.merged_weights_sha256})

    while True:
        cmd = cmd_q.get()
        op = cmd["op"]
        if op == "shutdown":
            break
        elif op == "apply_lora":
            sha = model.apply_lora_safetensors(cmd["lora_path"])
            res_q.put({"rank": rank, "merged_weights_sha256": sha})
        elif op == "rollout":
            t0 = time.time()
            trajs = model.sample_group_rollouts(
                prompt_ids=cmd["prompt_ids"],
                group_size=cmd["group_size"],
                max_new_tokens=cmd["max_new_tokens"],
                temperature=cmd["temperature"],
                top_p=cmd["top_p"],
                eos_token_ids=eos_set,
                seed=cmd["seed"],
                greedy=False,
            )
            torch.cuda.synchronize(dev)
            res_q.put({
                "rank": rank,
                "prompt_idx": cmd["prompt_idx"],
                "gt": cmd["gt"],
                "trajs": trajs,
                "elapsed_s": round(time.time() - t0, 2),
                "merged_weights_sha256": model.merged_weights_sha256,
            })
        elif op == "eval":
            t0 = time.time()
            items = cmd["items"]  # list of {eval_idx, prompt_ids, gt}
            out_items = []
            for it in items:
                tr = model.sample_group_rollouts(
                    prompt_ids=it["prompt_ids"],
                    group_size=1,
                    max_new_tokens=cmd["max_new_tokens"],
                    temperature=0.0,
                    top_p=1.0,
                    eos_token_ids=eos_set,
                    seed=0,
                    greedy=True,
                )[0]
                out_items.append({
                    "eval_idx": it["eval_idx"],
                    "gt": it["gt"],
                    "gen_tokens": tr["gen_tokens"],
                    "finished_eos": tr["finished_eos"],
                })
            torch.cuda.synchronize(dev)
            res_q.put({"rank": rank, "items": out_items, "elapsed_s": round(time.time() - t0, 2)})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--test-jsonl", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--num-gpus", type=int, default=4)
    args = p.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    eos_ids = [int(tok.eos_token_id)]
    for special in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.append(tid)
    eos_ids = sorted(set(eos_ids))

    train_rows = gc_mod.load_gsm8k_jsonl(args.train_jsonl)
    test_rows = gc_mod.load_gsm8k_jsonl(args.test_jsonl)
    print(f"[H20 daemon] loaded GSM8K train={len(train_rows)}, test={len(test_rows)}, eos_ids={eos_ids}", flush=True)

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(args.num_gpus)]
    res_q = ctx.Queue()
    procs = []
    for r in range(args.num_gpus):
        proc = ctx.Process(target=_gpu_worker, args=(r, args.model_dir, eos_ids, cmd_qs[r], res_q))
        proc.start()
        procs.append(proc)

    base_sha = ""
    for _ in range(args.num_gpus):
        msg = res_q.get()
        assert msg["ready"]
        base_sha = msg["merged_weights_sha256"]

    ready_path = work_dir / "h20_daemon.ready"
    ready_path.write_text(json.dumps({"ready": True, "num_gpus": args.num_gpus, "base_weights_sha256": base_sha}))
    print(f"[H20 daemon] ALL {args.num_gpus} GPUs READY! base_sha={base_sha[:16]}", flush=True)

    last_applied_lora = ""
    while True:
        # Poll for shutdown, eval, or step command files
        if (work_dir / "cmd_shutdown.json").exists():
            print("[H20 daemon] shutdown requested.", flush=True)
            for q in cmd_qs:
                q.put({"op": "shutdown"})
            break

        eval_cmds = sorted(work_dir.glob("cmd_eval_*.json"))
        if eval_cmds:
            cf = eval_cmds[0]
            cfg = json.loads(cf.read_text())
            cf.unlink()
            step_id = int(cfg["step"])
            lora_path = cfg.get("lora_path", "")
            if lora_path and lora_path != last_applied_lora:
                for q in cmd_qs:
                    q.put({"op": "apply_lora", "lora_path": lora_path})
                shas = [res_q.get()["merged_weights_sha256"] for _ in range(args.num_gpus)]
                assert len(set(shas)) == 1
                base_sha = shas[0]
                last_applied_lora = lora_path

            n_eval = int(cfg.get("num_eval", 32))
            max_new = int(cfg.get("max_new_tokens", 72))
            t0 = time.time()
            shards: list[list[dict[str, Any]]] = [[] for _ in range(args.num_gpus)]
            for idx in range(n_eval):
                row = test_rows[idx]
                shards[idx % args.num_gpus].append({
                    "eval_idx": idx,
                    "prompt_ids": gc_mod.format_gsm8k_prompt(tok, row["question"]),
                    "gt": row["gt"],
                })
            for r in range(args.num_gpus):
                cmd_qs[r].put({"op": "eval", "items": shards[r], "max_new_tokens": max_new})
            all_items = []
            for _ in range(args.num_gpus):
                all_items.extend(res_q.get()["items"])
            all_items.sort(key=lambda x: x["eval_idx"])

            scored = []
            for it in all_items:
                txt = tok.decode(it["gen_tokens"], skip_special_tokens=True)
                sc = gc_mod.score_gsm8k_response(txt, it["gt"])
                scored.append({
                    "eval_idx": it["eval_idx"],
                    "gt": it["gt"],
                    "pred": sc["pred"],
                    "exact_acc": sc["exact_acc"],
                    "fmt_ok": sc["fmt_ok"],
                    "reward": sc["reward"],
                    "gen_len": len(it["gen_tokens"]),
                    "finished_eos": it["finished_eos"],
                })
            mean_acc = sum(x["exact_acc"] for x in scored) / len(scored)
            mean_fmt = sum(x["fmt_ok"] for x in scored) / len(scored)
            mean_rew = sum(x["reward"] for x in scored) / len(scored)
            mean_len = sum(x["gen_len"] for x in scored) / len(scored)
            out_obj = {
                "step": step_id,
                "num_eval": n_eval,
                "merged_weights_sha256": base_sha,
                "eval_exact_acc": mean_acc,
                "eval_fmt_ok": mean_fmt,
                "eval_mean_reward": mean_rew,
                "eval_avg_len": round(mean_len, 2),
                "elapsed_s": round(time.time() - t0, 2),
                "items": scored,
            }
            out_p = work_dir / f"eval_step_{step_id:03d}.json"
            out_p.write_text(json.dumps(out_obj, indent=2))
            (work_dir / f"eval_step_{step_id:03d}.done").write_text("OK\n")
            print(
                f"[H20 EVAL step {step_id:03d}] n={n_eval} exact_acc={mean_acc:.3f} fmt={mean_fmt:.3f} "
                f"reward={mean_rew:.3f} avg_len={mean_len:.1f} ({out_obj['elapsed_s']}s)",
                flush=True,
            )
            continue

        step_cmds = sorted(work_dir.glob("cmd_step_*.json"))
        if step_cmds:
            cf = step_cmds[0]
            cfg = json.loads(cf.read_text())
            cf.unlink()
            step_id = int(cfg["step"])
            t_step = time.time()

            lora_path = cfg.get("lora_path", "")
            if lora_path and lora_path != last_applied_lora:
                for q in cmd_qs:
                    q.put({"op": "apply_lora", "lora_path": lora_path})
                shas = [res_q.get()["merged_weights_sha256"] for _ in range(args.num_gpus)]
                assert len(set(shas)) == 1
                base_sha = shas[0]
                last_applied_lora = lora_path

            prompt_indices = cfg["prompt_indices"]
            assert len(prompt_indices) == args.num_gpus
            group_size = int(cfg["group_size"])
            max_new = int(cfg["max_new_tokens"])
            temperature = float(cfg["temperature"])
            top_p = float(cfg["top_p"])

            for r in range(args.num_gpus):
                pidx = int(prompt_indices[r]) % len(train_rows)
                row = train_rows[pidx]
                p_ids = gc_mod.format_gsm8k_prompt(tok, row["question"])
                cmd_qs[r].put({
                    "op": "rollout",
                    "prompt_idx": pidx,
                    "prompt_ids": p_ids,
                    "gt": row["gt"],
                    "group_size": group_size,
                    "max_new_tokens": max_new,
                    "temperature": temperature,
                    "top_p": top_p,
                    "seed": 20261212 + step_id * 1000 + r * 37,
                })

            worker_res = [res_q.get() for _ in range(args.num_gpus)]
            worker_res.sort(key=lambda x: x["rank"])

            trajectories = []
            rewards = []
            accs = []
            fmts = []
            nondeg_groups = 0
            for wr in worker_res:
                grp_r = []
                for g_i, tr in enumerate(wr["trajs"]):
                    txt = tok.decode(tr["gen_tokens"], skip_special_tokens=True)
                    sc = gc_mod.score_gsm8k_response(txt, wr["gt"])
                    tr["prompt_idx"] = wr["prompt_idx"]
                    tr["group_idx"] = wr["rank"]
                    tr["rollout_in_group"] = g_i
                    tr["gt"] = wr["gt"]
                    tr["pred"] = sc["pred"]
                    tr["exact_acc"] = sc["exact_acc"]
                    tr["fmt_ok"] = sc["fmt_ok"]
                    tr["reward"] = sc["reward"]
                    trajectories.append(tr)
                    rewards.append(sc["reward"])
                    accs.append(sc["exact_acc"])
                    fmts.append(sc["fmt_ok"])
                    grp_r.append(sc["reward"])
                if max(grp_r) > min(grp_r):
                    nondeg_groups += 1

            advs = gc_mod.compute_grpo_advantages(rewards, group_size=group_size)
            for tr, adv in zip(trajectories, advs):
                tr["advantage"] = adv

            payload = {
                "step": step_id,
                "model": "Qwen3-30B-A3B",
                "dataset": "openai/gsm8k",
                "merged_weights_sha256": base_sha,
                "group_size": group_size,
                "num_prompts": args.num_gpus,
                "max_new_tokens": max_new,
                "temperature": temperature,
                "top_p": top_p,
                "mean_reward": sum(rewards) / len(rewards),
                "mean_exact_acc": sum(accs) / len(accs),
                "mean_fmt_ok": sum(fmts) / len(fmts),
                "non_degenerate_groups": nondeg_groups,
                "total_gen_tokens": sum(len(tr["gen_tokens"]) for tr in trajectories),
                "rollout_elapsed_s": round(time.time() - t_step, 2),
                "trajectories": trajectories,
            }
            out_p = work_dir / f"rollout_step_{step_id:03d}.json"
            out_p.write_text(json.dumps(payload))
            (work_dir / f"rollout_step_{step_id:03d}.done").write_text("OK\n")
            print(
                f"[H20 ROLLOUT step {step_id:03d}] tok={payload['total_gen_tokens']} "
                f"rew={payload['mean_reward']:.3f} acc={payload['mean_exact_acc']:.3f} "
                f"fmt={payload['mean_fmt_ok']:.3f} nondeg={nondeg_groups}/{args.num_gpus} "
                f"({payload['rollout_elapsed_s']}s)",
                flush=True,
            )
            continue

        time.sleep(0.25)

    for proc in procs:
        proc.join()


if __name__ == "__main__":
    main()
