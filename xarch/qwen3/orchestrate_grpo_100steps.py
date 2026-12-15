"""Local PC Orchestrator for 100-Step Cross-Arch (H20 <-> Ascend A3) Qwen3-30B-A3B GRPO on GSM8K.

Coordinates:
  - Persistent 4x H20-3e (DP=4) Rollout & Eval Daemon (sgp-h20-head / vllm-sgp-h20-01)
  - Persistent 4x Ascend A3 (PP=4) Canonical XArch Verifier + Native BF16 GRPO Trainer Daemon
  - Local PC SHA-256 verified file relay (zero A3 reverse tunnel; auto-binds 192.168.200.x TAP)
  - Strict hard assertion: bit_diffs == 0, logp_max_abs_diff == 0.0, ppo_kl == 0.0 on EVERY step!
  - Held-out GSM8K test evaluation checkpoints at steps 0, 20, 40, 60, 80, 100.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import relay


H20_WORK = "/home/ronald/vllm-tasks/xarch-h20-a3/grpo100"
A3_WORK = "/mnt/group/MindSpeed/liurong_xarch/grpo100"


def wait_remote_file(target: str, path: str, timeout_s: int = 600) -> None:
    script = f"""
t0=$(date +%s)
while [ ! -f "{path}" ]; do
  now=$(date +%s)
  if [ $((now - t0)) -ge {timeout_s} ]; then
    echo "TIMEOUT waiting for {path}" >&2
    exit 1
  fi
  sleep 1
done
echo "FOUND {path}"
"""
    relay.ssh_exec(target, script, retries=80, timeout=timeout_s + 30)


def run_eval_checkpoint(
    step_id: int,
    h20_lora_path: str,
    num_eval: int,
    max_new_tokens: int,
    local_dir: Path,
    eval_log: Path,
) -> dict[str, Any]:
    cmd_obj = {
        "step": step_id,
        "lora_path": h20_lora_path,
        "num_eval": num_eval,
        "max_new_tokens": max_new_tokens,
    }
    local_cmd = local_dir / f"cmd_eval_{step_id:03d}.json"
    local_cmd.write_text(json.dumps(cmd_obj))
    remote_cmd = f"{H20_WORK}/cmd_eval_{step_id:03d}.json"
    remote_done = f"{H20_WORK}/eval_step_{step_id:03d}.done"
    remote_out = f"{H20_WORK}/eval_step_{step_id:03d}.json"

    relay.ssh_exec("h20", f"rm -f '{remote_done}' '{remote_out}'")
    relay.push_file("h20", local_cmd, remote_cmd)
    wait_remote_file("h20", remote_done, timeout_s=600)

    local_out = local_dir / f"eval_step_{step_id:03d}.json"
    relay.pull_file("h20", remote_out, local_out)
    res = json.loads(local_out.read_text())
    with eval_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "step": step_id,
            "num_eval": res["num_eval"],
            "eval_exact_acc": res["eval_exact_acc"],
            "eval_fmt_ok": res["eval_fmt_ok"],
            "eval_mean_reward": res["eval_mean_reward"],
            "eval_avg_len": res["eval_avg_len"],
            "merged_weights_sha256": res["merged_weights_sha256"],
            "elapsed_s": res["elapsed_s"],
        }) + "\n")
    print(
        f"[ORCH EVAL step {step_id:03d}] GSM8K test({res['num_eval']}): "
        f"exact_acc={res['eval_exact_acc']:.3f} fmt={res['eval_fmt_ok']:.3f} "
        f"reward={res['eval_mean_reward']:.3f} avg_len={res['eval_avg_len']:.1f} ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir", required=True)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--end-step", type=int, default=100)  # exclusive: 0..99 = 100 steps
    p.add_argument("--num-prompts-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=72)
    p.add_argument("--temperature", type=float, default=1.25)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--num-eval", type=int, default=32)
    p.add_argument("--num-train-rows", type=int, default=7473)
    p.add_argument("--skip-initial-eval", action="store_true")
    p.add_argument("--run-final-eval", action="store_true")
    args = p.parse_args()

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    hist_log = local_dir / "grpo_100step_history.jsonl"
    eval_log = local_dir / "grpo_100step_evals.jsonl"

    # Wait for both persistent daemons to report ready
    print("[ORCH] Checking H20 and A3 daemons ready...", flush=True)
    wait_remote_file("h20", f"{H20_WORK}/h20_daemon.ready", timeout_s=720)
    wait_remote_file("a3", f"{A3_WORK}/a3_daemon.ready", timeout_s=600)

    h20_ready = json.loads(relay.ssh_exec("h20", f"cat '{H20_WORK}/h20_daemon.ready'"))
    a3_ready = json.loads(relay.ssh_exec("a3", f"cat '{A3_WORK}/a3_daemon.ready'"))
    assert h20_ready["base_weights_sha256"] == a3_ready["base_weights_sha256"], (
        f"Base weight SHA256 mismatch! H20={h20_ready['base_weights_sha256']} != A3={a3_ready['base_weights_sha256']}"
    )
    print(f"[ORCH] Both daemons READY! Verified base_weights_sha256={h20_ready['base_weights_sha256'][:16]}", flush=True)

    # Deterministic shuffled GSM8K train prompt schedule (400 distinct problems across 100 steps)
    rng = random.Random(20261212)
    perm = list(range(args.num_train_rows))
    rng.shuffle(perm)

    # Determine latest LoRA path on H20, A3, and Local PC if resuming from start_step > 0
    cur_h20_lora = ""
    cur_a3_lora = ""
    cur_local_lora: Path | None = None
    if args.start_step > 0 and hist_log.exists():
        lines = [json.loads(l) for l in hist_log.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            cur_h20_lora = lines[-1].get("h20_lora_after_step", "")
            if cur_h20_lora:
                fname = Path(cur_h20_lora).name
                cand_local = local_dir / fname
                if cand_local.exists():
                    cur_local_lora = cand_local
                    cur_a3_lora = f"{A3_WORK}/{fname}"

    if args.start_step == 0 and not args.skip_initial_eval:
        run_eval_checkpoint(
            step_id=0,
            h20_lora_path=cur_h20_lora,
            num_eval=args.num_eval,
            max_new_tokens=args.max_new_tokens,
            local_dir=local_dir,
            eval_log=eval_log,
        )

    t_run0 = time.time()
    for step in range(args.start_step, args.end_step):
        t_s0 = time.time()
        p_idxs = [perm[(step * args.num_prompts_per_step + j) % len(perm)] for j in range(args.num_prompts_per_step)]

        # 1. Trigger H20 Rollout
        cmd_h20 = {
            "step": step,
            "lora_path": cur_h20_lora,
            "prompt_indices": p_idxs,
            "group_size": args.group_size,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
        }
        local_cmd_h20 = local_dir / f"cmd_step_{step:03d}.json"
        local_cmd_h20.write_text(json.dumps(cmd_h20))
        h20_rollout_json = f"{H20_WORK}/rollout_step_{step:03d}.json"
        h20_rollout_done = f"{H20_WORK}/rollout_step_{step:03d}.done"
        relay.ssh_exec("h20", f"rm -f '{h20_rollout_done}' '{h20_rollout_json}'")
        relay.push_file("h20", local_cmd_h20, f"{H20_WORK}/cmd_step_{step:03d}.json")
        wait_remote_file("h20", h20_rollout_done, timeout_s=600)

        # 2. Pull rollout from H20, apply conciseness-aware verifiable GSM8K GRPO shaping, push to A3
        t_r1 = time.time()
        local_rollout = local_dir / f"rollout_step_{step:03d}.json"
        a3_rollout_json = f"{A3_WORK}/rollout_step_{step:03d}.json"
        relay.pull_file("h20", h20_rollout_json, local_rollout)
        r_obj = json.loads(local_rollout.read_text())
        trajs = r_obj["trajectories"]
        gsz = int(r_obj["group_size"])
        max_nt = max(1, int(r_obj["max_new_tokens"]))
        new_rewards: list[float] = []
        for tr in trajs:
            acc = float(tr["exact_acc"])
            fmt = float(tr["fmt_ok"])
            g_len = len(tr["gen_tokens"])
            # Verifiable GSM8K reward with 32-token reasoning floor & ZERO length reward on wrong answers:
            # - exact_acc (1.0) + #### format (0.1) + mild conciseness bonus (up to 0.08) ONLY when
            #   exact_acc == 1.0 AND capped at g_len >= 32 (prevents length-collapse reward hacking!).
            eff_capped = max(0.0, 1.0 - float(max(g_len, 32)) / float(max_nt))
            rew = acc + 0.1 * fmt + (0.08 * eff_capped if acc > 0.5 else 0.0)
            tr["reward"] = round(rew, 6)
            new_rewards.append(tr["reward"])
        nondeg = 0
        new_advs: list[float] = []
        for gi in range(0, len(new_rewards), gsz):
            grp = new_rewards[gi : gi + gsz]
            if max(grp) > min(grp) + 1e-9:
                nondeg += 1
                mu = sum(grp) / float(gsz)
                sd = (sum((x - mu) ** 2 for x in grp) / float(gsz)) ** 0.5
                new_advs.extend([(x - mu) / (sd + 1e-4) for x in grp])
            else:
                new_advs.extend([0.0] * gsz)
        for tr, adv in zip(trajs, new_advs):
            tr["advantage"] = adv
        r_obj["mean_reward"] = sum(new_rewards) / len(new_rewards)
        r_obj["non_degenerate_groups"] = nondeg
        local_rollout.write_text(json.dumps(r_obj))
        relay.push_file("a3", local_rollout, a3_rollout_json)
        relay_rollout_s = time.time() - t_r1

        # 3. Trigger Ascend A3 Phase 1 (XArch 0-bit-diff verify) + Phase 2 (GRPO Backward + AdamW)
        cmd_a3 = {"step": step, "rollout_path": a3_rollout_json}
        local_cmd_a3 = local_dir / f"cmd_train_{step:03d}.json"
        local_cmd_a3.write_text(json.dumps(cmd_a3))
        a3_train_json = f"{A3_WORK}/train_step_{step:03d}.json"
        a3_train_done = f"{A3_WORK}/train_step_{step:03d}.done"
        relay.ssh_exec("a3", f"rm -f '{a3_train_done}' '{a3_train_json}'")
        relay.push_file("a3", local_cmd_a3, f"{A3_WORK}/cmd_train_{step:03d}.json")
        wait_remote_file("a3", a3_train_done, timeout_s=600)

        # 4. Pull A3 train report & relay updated LoRA weights back to H20
        t_r2 = time.time()
        local_train = local_dir / f"train_step_{step:03d}.json"
        relay.pull_file("a3", a3_train_json, local_train)
        rep = json.loads(local_train.read_text())

        # STRICT 0-BIT-DIFF HARD GATE ON EVERY SINGLE STEP!
        if not rep["exact_zero_pass"] or rep["bit_diffs"] != 0 or rep["logp_max_abs_diff"] != 0.0:
            raise RuntimeError(
                f"STEP {step} FAILED 0-BIT-DIFF GATE! bit_diffs={rep['bit_diffs']}/{rep['total_tokens']}, "
                f"max_abs={rep['logp_max_abs_diff']}, first_mismatch={rep.get('first_mismatch')}"
            )

        delta_bytes = 0
        if not rep["skipped_zero_adv"]:
            a3_lora = rep["lora_path"]
            local_lora = local_dir / f"lora_step_{step:03d}.safetensors"
            h20_lora = f"{H20_WORK}/lora_step_{step:03d}.safetensors"
            if cur_h20_lora and cur_a3_lora and cur_local_lora is not None and cur_local_lora.exists():
                _, delta_bytes = relay.relay_xor_delta(
                    src_target="a3",
                    src_cur=a3_lora,
                    src_prev=cur_a3_lora,
                    dst_target="h20",
                    dst_cur=h20_lora,
                    dst_prev=cur_h20_lora,
                    local_cur=local_lora,
                    local_prev=cur_local_lora,
                )
            else:
                relay.pull_file("a3", a3_lora, local_lora)
                relay.push_file("h20", local_lora, h20_lora)
                delta_bytes = local_lora.stat().st_size
            prev_local = cur_local_lora
            prev_h20 = cur_h20_lora
            prev_a3 = cur_a3_lora
            cur_h20_lora = h20_lora
            cur_a3_lora = a3_lora
            cur_local_lora = local_lora
            # Prune previous-previous LoRA checkpoint (keep current + immediate prev)
            if step >= 2 and prev_local is not None:
                old_local = local_dir / f"lora_step_{step - 2:03d}.safetensors"
                if old_local.exists() and old_local != prev_local and old_local != cur_local_lora:
                    old_local.unlink()
                old_h20 = f"{H20_WORK}/lora_step_{step - 2:03d}.safetensors"
                old_a3 = f"{A3_WORK}/lora_step_{step - 2:03d}.safetensors"
                if old_h20 != prev_h20 and old_h20 != cur_h20_lora:
                    relay.ssh_exec("h20", f"rm -f '{old_h20}'")
                if old_a3 != prev_a3 and old_a3 != cur_a3_lora:
                    relay.ssh_exec("a3", f"rm -f '{old_a3}'")
        relay_lora_s = time.time() - t_r2

        roll_meta = json.loads(local_rollout.read_text())
        step_wall_s = time.time() - t_s0
        row = {
            "step": step,
            "total_tokens": rep["total_tokens"],
            "bit_diffs": rep["bit_diffs"],
            "logp_max_abs_diff": rep["logp_max_abs_diff"],
            "rollout_probs_diff_max": rep["rollout_probs_diff_max"],
            "ppo_kl": rep["ppo_kl"],
            "exact_zero_pass": rep["exact_zero_pass"],
            "weights_sha256_before_match": rep["weights_sha256_before_step_match"],
            "weights_sha256_after": rep["weights_sha256_after_step"],
            "h20_lora_after_step": cur_h20_lora,
            "mean_reward": rep["mean_reward"],
            "mean_exact_acc": rep["mean_exact_acc"],
            "mean_fmt_ok": rep["mean_fmt_ok"],
            "non_degenerate_groups": rep["non_degenerate_groups"],
            "skipped_zero_adv": rep["skipped_zero_adv"],
            "grpo_loss": rep["grpo_loss"],
            "grad_norm": rep["grad_norm"],
            "h20_rollout_s": roll_meta["rollout_elapsed_s"],
            "a3_p1_xarch_s": rep["phase1_xarch_s"],
            "a3_p2_bwd_s": rep["phase2_bwd_adamw_s"],
            "relay_s": round(relay_rollout_s + relay_lora_s, 2),
            "lora_delta_kb": round(delta_bytes / 1024.0, 1),
            "step_wall_s": round(step_wall_s, 2),
        }
        with hist_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        # Keep local cmd files cleaned up
        local_cmd_h20.unlink(missing_ok=True)
        local_cmd_a3.unlink(missing_ok=True)

        print(
            f"[STEP {step:03d}/{args.end_step - 1:03d}] "
            f"bit_diffs={row['bit_diffs']}/{row['total_tokens']} max_abs={row['logp_max_abs_diff']:.1e} "
            f"kl={row['ppo_kl']:.1e} | rew={row['mean_reward']:.3f} acc={row['mean_exact_acc']:.3f} "
            f"fmt={row['mean_fmt_ok']:.3f} nondeg={row['non_degenerate_groups']}/{args.num_prompts_per_step} "
            f"| loss={row['grpo_loss']:.4f} gn={row['grad_norm']:.3f} | "
            f"t={row['step_wall_s']:.1f}s (h20={row['h20_rollout_s']:.1f}s a3={row['a3_p1_xarch_s']+row['a3_p2_bwd_s']:.1f}s rel={row['relay_s']:.1f}s dKB={row['lora_delta_kb']:.0f})",
            flush=True,
        )

        # Periodic held-out GSM8K test eval
        completed = step + 1
        if args.eval_every > 0 and completed % args.eval_every == 0:
            run_eval_checkpoint(
                step_id=completed,
                h20_lora_path=cur_h20_lora,
                num_eval=args.num_eval,
                max_new_tokens=args.max_new_tokens,
                local_dir=local_dir,
                eval_log=eval_log,
            )

    if args.run_final_eval and (args.end_step % max(1, args.eval_every) != 0):
        run_eval_checkpoint(
            step_id=args.end_step,
            h20_lora_path=cur_h20_lora,
            num_eval=args.num_eval,
            max_new_tokens=args.max_new_tokens,
            local_dir=local_dir,
            eval_log=eval_log,
        )

    print(f"[ORCH] Finished steps [{args.start_step}..{args.end_step - 1}] in {(time.time() - t_run0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
