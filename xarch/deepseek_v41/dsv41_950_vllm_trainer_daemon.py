"""Persistent Real-vLLM-Ascend Verifier + GRPO LoRA Trainer Daemon on Ascend 950DT (8x 950DT).

Supports B=32+ and max_tokens=2048 via micro-batched real `vllm-ascend` (`prompt_logprobs=1`)
verification + single-NPU (`npu:7`, layers 35..39) gradient-checkpointed GRPO LoRA training.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

import vllm
import vllm_ascend
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from dsv41_950_trainer import DSV41TopLayersGRPOTrainer
from vllm_xarch_dsv41_plugin import get_active_vllm_model, install_vllm_xarch_dsv41_plugin


def _f32_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _normalize_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return f"{val:.6g}"
    except Exception:
        return s


def _extract_gt(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_text)
    return _normalize_num(m.group(1)) if m else ""


def _score_gsm8k(text: str, gt: str) -> dict:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", text)
    if m:
        pred = _normalize_num(m.group(1))
        ok = bool(gt) and (pred == gt)
        return {"pred": pred, "exact_acc": 1.0 if ok else 0.0, "fmt_ok": 1.0, "reward": (1.0 if ok else 0.0) + 0.1}
    m2 = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m2:
        nums = re.findall(r"[-+]?[\d,\.]+", m2[-1])
        if nums:
            pred = _normalize_num(nums[-1])
            ok = bool(gt) and (pred == gt)
            return {"pred": pred, "exact_acc": 1.0 if ok else 0.0, "fmt_ok": 0.0, "reward": 1.0 if ok else 0.0}
    return {"pred": "", "exact_acc": 0.0, "fmt_ok": 0.0, "reward": 0.0}


def _compute_grpo_advantages(rewards: list[float], gen_lens: list[int], group_size: int, eps: float = 1e-4) -> list[float]:
    advs: list[float] = []
    for i in range(0, len(rewards), group_size):
        grp = list(rewards[i : i + group_size])
        if max(grp) == min(grp):
            lens = gen_lens[i : i + group_size]
            if max(lens) != min(lens):
                grp = [r - 1e-3 * float(l) for r, l in zip(grp, lens)]
            else:
                grp = [r + 1e-3 * (1.0 if (k % 2 == 0) else -1.0) for k, r in enumerate(grp)]
        mean = sum(grp) / float(len(grp))
        var = sum((x - mean) ** 2 for x in grp) / float(len(grp))
        std = math.sqrt(var)
        advs.extend([(x - mean) / (std + eps) for x in grp])
    return advs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--num-devices", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--verify-micro-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    install_vllm_xarch_dsv41_plugin(backend="npu", num_devices=args.num_devices)
    llm = LLM(
        model=args.ckpt,
        load_format="dummy",
        tensor_parallel_size=1,
        quantization="deepseek_v4_fp8",
        tokenizer_mode="deepseek_v41",
        trust_remote_code=True,
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.60,
        enforce_eager=True,
        logprobs_mode="raw_logprobs",
    )
    load_s = time.time() - t0
    vllm_model = get_active_vllm_model()
    xmodel = vllm_model.xarch_model
    trainer = DSV41TopLayersGRPOTrainer(xmodel, lr=args.lr)

    ready = {
        "engine": "vllm-ascend",
        "vllm_version": vllm.__version__,
        "vllm_ascend_version": getattr(vllm_ascend, "__version__", "unknown"),
        "backend": "npu",
        "num_devices": args.num_devices,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "load_s": round(load_s, 2),
        "base_weights_sha256": xmodel.base_weights_sha256,
        "weights_sha256": xmodel.current_weights_sha256(),
    }
    _atomic_write_json(work / "n950_ready.json", ready)
    print(
        f"[950-vLLM-Ascend-Daemon] READY in {load_s:.1f}s | vllm={vllm.__version__} | w_sha={ready['weights_sha256'][:16]}",
        flush=True,
    )

    stop_flag = work / "stop.flag"
    processed: set[str] = set()
    while not stop_flag.exists():
        cmds = sorted(work.glob("verify_cmd_step_*.json"))
        did_work = False
        for cmd_path in cmds:
            if cmd_path.name in processed:
                continue
            processed.add(cmd_path.name)
            did_work = True
            cmd = json.loads(cmd_path.read_text(encoding="utf-8"))
            step = int(cmd["step"])
            rollout_path = Path(cmd["rollout_path"])
            rollout = json.loads(rollout_path.read_text(encoding="utf-8"))

            w_sha_before = xmodel.current_weights_sha256()
            assert w_sha_before == rollout["weights_sha256"], (
                f"Weight SHA mismatch at Step {step}: 950={w_sha_before} vs H20={rollout['weights_sha256']}"
            )
            trajs = rollout["trajectories"]
            group_size = int(rollout["group_size"])
            mb_size = int(cmd.get("verify_micro_batch", args.verify_micro_batch))

            # --- Phase 1: Micro-batched real vllm-ascend exact old_logprobs + Layer-34 state capture ---
            t_v0 = time.time()
            sp_verify = SamplingParams(temperature=0.0, max_tokens=1, logprobs=None, prompt_logprobs=1)
            v_outs_all = []
            dumped_all: dict[tuple[int, ...], dict] = {}
            for mb0 in range(0, len(trajs), mb_size):
                mb1 = min(len(trajs), mb0 + mb_size)
                t_mb = time.time()
                vllm_model.clear_req_states()
                vllm_model.enable_layer_dump(35)
                prompts_mb = [
                    TokensPrompt(prompt_token_ids=list(tr["prompt_token_ids"]) + list(tr["gen_token_ids"]))
                    for tr in trajs[mb0:mb1]
                ]
                outs_mb = llm.generate(prompts_mb, sp_verify, use_tqdm=False)
                v_outs_all.extend(outs_mb)
                dumped_all.update(vllm_model.pop_dumped_states())
                vllm_model.enable_layer_dump(None)
                print(
                    f"  [950 Step {step} verify micro-batch {mb0}:{mb1}/{len(trajs)}] done in {time.time() - t_mb:.1f}s",
                    flush=True,
                )
            verify_s = time.time() - t_v0

            total_tokens = 0
            total_bit_diffs = 0
            max_abs_diff = 0.0
            rollout_probs_diff_max = 0.0
            kl_sum = 0.0
            rewards: list[float] = []
            exact_accs: list[float] = []
            fmt_oks: list[float] = []
            gen_lens: list[int] = []
            per_traj_audit = []

            for i, (tr, vo) in enumerate(zip(trajs, v_outs_all)):
                p_ids = list(tr["prompt_token_ids"])
                g_ids = list(tr["gen_token_ids"])
                p_len = len(p_ids)
                g_len = len(g_ids)
                plps = vo.prompt_logprobs
                assert plps is not None and len(plps) == p_len + g_len, (
                    f"Unexpected prompt_logprobs len={None if plps is None else len(plps)} vs {p_len + g_len}"
                )

                old_lps = [float(plps[p_len + k][g_ids[k]].logprob) for k in range(g_len)]
                old_u32 = [_f32_u32(v) for v in old_lps]
                h20_lps = [float(v) for v in tr["rollout_logprobs"]]
                h20_u32 = [int(v) for v in tr["rollout_logprobs_u32"]]

                t_bits = sum(a != b for a, b in zip(old_u32, h20_u32))
                t_max = max((abs(a - b) for a, b in zip(old_lps, h20_lps)), default=0.0)
                t_pdiff = max((abs(math.exp(a) - math.exp(b)) for a, b in zip(old_lps, h20_lps)), default=0.0)
                # Nonnegative Schulman KL estimator: mean(exp(delta) - delta - 1)
                t_kl = sum(math.exp(a - b) - (a - b) - 1.0 for a, b in zip(old_lps, h20_lps))

                total_tokens += g_len
                total_bit_diffs += t_bits
                max_abs_diff = max(max_abs_diff, t_max)
                rollout_probs_diff_max = max(rollout_probs_diff_max, t_pdiff)
                kl_sum += t_kl

                sc = _score_gsm8k(tr["text"], _extract_gt(tr["answer"]))
                rewards.append(sc["reward"])
                exact_accs.append(sc["exact_acc"])
                fmt_oks.append(sc["fmt_ok"])
                gen_lens.append(g_len)

                full_key = tuple(p_ids + g_ids)
                assert full_key in dumped_all, f"Missing dumped layer-34 state for traj {i}"
                tr["old_logprobs"] = old_lps
                tr["cached_state"] = dumped_all[full_key]
                per_traj_audit.append({
                    "traj_idx": i,
                    "prompt_len": p_len,
                    "gen_len": g_len,
                    "bit_diffs": t_bits,
                    "max_abs_diff": t_max,
                    "reward": sc["reward"],
                    "exact_acc": sc["exact_acc"],
                    "fmt_ok": sc["fmt_ok"],
                    "pred": sc["pred"],
                })

            ppo_kl = kl_sum / float(max(1, total_tokens))
            advs = _compute_grpo_advantages(rewards, gen_lens, group_size)
            for tr, adv in zip(trajs, advs):
                tr["advantage"] = adv

            print(
                f"[950 Step {step} Phase-1 VERIFY] B={len(trajs)} tokens={total_tokens} bit_diffs={total_bit_diffs} "
                f"logp_max_abs_diff={max_abs_diff:.3e} rollout_probs_diff_max={rollout_probs_diff_max:.3e} "
                f"ppo_kl={ppo_kl:.3e} mean_exact_acc={sum(exact_accs)/len(exact_accs):.3f} ({verify_s:.1f}s)",
                flush=True,
            )

            # --- Phase 2: Real Ascend 950DT GRPO LoRA Backward + AdamW + Weight Sync ---
            lora_out = work / f"lora_step_{step:03d}.safetensors"
            train_metrics = trainer.train_grpo_step(trajs, lora_out)
            for tr in trajs:
                tr.pop("cached_state", None)
            dumped_all.clear()

            w_sha_after = vllm_model.reload_lora(str(lora_out))
            print(
                f"[950 Step {step} Phase-2 TRAIN (Canonical-Fwd)] "
                f"train_vs_rollout_bit_diffs={train_metrics['train_vs_rollout_bit_diffs']} "
                f"train_vs_verify_bit_diffs={train_metrics['train_vs_verify_bit_diffs']} "
                f"ratio_max_err={train_metrics['train_pre_update_ratio_max_abs_err']:.3e} "
                f"clip_frac={train_metrics['train_pre_update_clip_frac']:.3e} | "
                f"loss={train_metrics['grpo_loss']:.6f} "
                f"grad_norm={train_metrics['grad_norm']:.6f} lora_B_l2={train_metrics['lora_B_l2_norm']:.6f} "
                f"w_sha: {w_sha_before[:16]} -> {w_sha_after[:16]} ({train_metrics['train_s']:.1f}s)",
                flush=True,
            )

            result = {
                "step": step,
                "verify_engine": "vllm-ascend",
                "vllm_version": vllm.__version__,
                "vllm_ascend_version": ready["vllm_ascend_version"],
                "batch_size": len(trajs),
                "weights_sha256_before": w_sha_before,
                "weights_sha256_after": w_sha_after,
                "weights_changed": w_sha_after != w_sha_before,
                "total_tokens": total_tokens,
                "min_gen_len": min(gen_lens),
                "mean_gen_len": round(total_tokens / max(1, len(gen_lens)), 1),
                "max_gen_len": max(gen_lens),
                "bit_diffs": total_bit_diffs,
                "logp_max_abs_diff": max_abs_diff,
                "rollout_probs_diff_max": rollout_probs_diff_max,
                "ppo_kl": ppo_kl,
                "verify_s": round(verify_s, 2),
                "mean_reward": round(sum(rewards) / max(1, len(rewards)), 4),
                "mean_exact_acc": round(sum(exact_accs) / max(1, len(exact_accs)), 4),
                "mean_fmt_ok": round(sum(fmt_oks) / max(1, len(fmt_oks)), 4),
                "advantages": [round(a, 4) for a in advs],
                "train": train_metrics,
                "per_traj": per_traj_audit,
            }
            res_path = work / f"step_{step:03d}_result.json"
            _atomic_write_json(res_path, result)
            print(f"[950-vLLM-Ascend-Daemon] Step {step} saved {res_path.name}", flush=True)

        if not did_work:
            time.sleep(1.0)

    print("[950-vLLM-Ascend-Daemon] Received stop.flag, exiting cleanly.", flush=True)


if __name__ == "__main__":
    main()
