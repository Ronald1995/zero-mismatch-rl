"""Local PC Orchestrator for 2-Step GSM8K GRPO Cross-Arch Alignment on DeepSeek-V4.1-Flash-1017:
  - Batch Size          : 16 trajectories / step (4 GSM8K prompts x group_size=4)
  - Max Gen Length      : 2048 tokens (2K)
  - Rollout Engine      : NVIDIA H20-3e (4x H20-3e) running real `vllm 0.31.0`
  - Training Engine     : Huawei Ascend 950DT (8x 950DT) running standalone pure-PyTorch
                          (`torch` + `torch_npu`, ZERO `vLLM` / `vLLM-Ascend`) full-40-layer
                          LoRA GRPO Trainer (layers 0..39, 160 LoRA pairs, 4,935,680 FP32 params)
  - Objective           : BOTH Step 0 AND Step 1 (after live 40-layer LoRA weight sync) achieve
                          train_vs_rollout_bit_diffs == 0, logp_max_abs_diff == 0.0,
                          rollout_probs_diff_max == 0.0, ppo_kl == 0.0, ratio_max_err == 0.0,
                          and non-zero gradients + weight updates across all 40 layers!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("XARCH_BASE_DIR", str(Path(__file__).resolve().parent)))
sys.path.insert(0, str(BASE))
import relay950 as r

RUN_DIR = BASE / "grpo_2steps_b16_40l_run"
RUN_DIR.mkdir(parents=True, exist_ok=True)

H20_CODE = os.environ.get("XARCH_GPU_CODE", "/workspace/xarch_dsv41/code")
H20_WORK = os.environ.get("XARCH_GPU_WORK", "/workspace/xarch_dsv41/work/grpo_2steps_b16_40l")
H20_CKPT = os.environ.get("XARCH_GPU_CKPT", "/models/DeepSeek-V4.1-Flash-1017")
H20_GSM8K = os.environ.get("XARCH_GPU_GSM8K", "/datasets/gsm8k/train.jsonl")

N950_CODE = os.environ.get("XARCH_NPU_CODE", "/workspace/xarch_dsv41/code")
N950_WORK = os.environ.get("XARCH_NPU_WORK", "/workspace/xarch_dsv41/work/grpo_2steps_b16_40l")
N950_CKPT = os.environ.get("XARCH_NPU_CKPT", "/models/DeepSeek-V4.1-Flash-1017")

H20_CODE_FILES = [
    ("dsv41_xarch_ops.py", "dsv41_xarch_ops.py"),
    ("dsv41_xarch_model.py", "dsv41_xarch_model.py"),
    ("vllm_xarch_dsv41_plugin.py", "vllm_xarch_dsv41_plugin.py"),
    ("dsv41_h20_vllm_daemon.py", "dsv41_h20_vllm_daemon.py"),
    ("ref_inference/engram.py", "ref_inference/engram.py"),
]

N950_CODE_FILES = [
    ("dsv41_xarch_ops.py", "dsv41_xarch_ops.py"),
    ("dsv41_xarch_model.py", "dsv41_xarch_model.py"),
    ("dsv41_950_trainer.py", "dsv41_950_trainer.py"),
    ("dsv41_950_pytorch_trainer_daemon.py", "dsv41_950_pytorch_trainer_daemon.py"),
    ("ref_inference/engram.py", "ref_inference/engram.py"),
]


def push_code(n950_target: str) -> None:
    for rel_src, rel_dst in H20_CODE_FILES:
        print(f"[push h20] {rel_src}", flush=True)
        r.push_file("h20", BASE / rel_src, f"{H20_CODE}/{rel_dst}")
    for rel_src, rel_dst in N950_CODE_FILES:
        print(f"[push {n950_target}] {rel_src}", flush=True)
        r.push_file(n950_target, BASE / rel_src, f"{N950_CODE}/{rel_dst}")


def wait_remote_file(
    target: str,
    remote_path: str,
    label: str,
    timeout_s: int = 5400,
    h20_jid: str | None = None,
) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        out = r.ssh_exec(target, f"[ -f '{remote_path}' ] && echo YES || echo NO", retries=8, timeout=30).strip()
        if out == "YES":
            return
        if target == "h20" and h20_jid is not None:
            st = r.ssh_exec("h20", f"squeue -j {h20_jid} -h -o '%T' || true", retries=5, timeout=30).strip()
            if not st:
                log = r.ssh_exec("h20", f"tail -n 60 {H20_WORK}/h20_daemon.log || true", retries=2, timeout=30)
                raise RuntimeError(f"H20 job {h20_jid} exited unexpectedly while waiting for {label}!\n{log}")
        elif target != "h20":
            alive = r.docker_exec_950(
                target, "pgrep -f dsv41_950_pytorch_trainer_daemon.py || echo DEAD", retries=5, timeout=30
            ).strip()
            if alive == "DEAD":
                log = r.ssh_exec(target, f"tail -n 60 {N950_WORK}/n950_daemon.log || true", retries=2, timeout=30)
                raise RuntimeError(f"950 pure-PyTorch daemon exited unexpectedly while waiting for {label}!\n{log}")
        elapsed = int(time.time() - t0)
        print(f"  [wait {label}] {elapsed}s elapsed...", flush=True)
        time.sleep(20)
    raise TimeoutError(f"Timed out waiting {timeout_s}s for {label} ({remote_path})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h20-node", default=os.environ.get("XARCH_GPU_NODE", "gpu-node-0"))
    ap.add_argument("--h20-time", default="01:30:00")
    ap.add_argument("--n950-target", default="n0", choices=("n0", "n1"))
    ap.add_argument("--train-micro-batch", type=int, default=8)
    ap.add_argument("--reuse-950", action="store_true")
    cli = ap.parse_args()

    n950_target = cli.n950_target
    if not cli.reuse_950:
        push_code(n950_target)
    else:
        for rel_src, rel_dst in H20_CODE_FILES:
            r.push_file("h20", BASE / rel_src, f"{H20_CODE}/{rel_dst}")

    r.ssh_exec("h20", f"rm -rf '{H20_WORK}' && mkdir -p '{H20_WORK}'")
    if not cli.reuse_950:
        r.ssh_exec(n950_target, f"rm -rf '{N950_WORK}' && mkdir -p '{N950_WORK}'")
        r.docker_exec_950(n950_target, "pkill -f dsv41_950_pytorch_trainer_daemon.py || true", retries=2, timeout=20)

    # 1. Submit persistent H20 real-vLLM daemon on 4x H20-3e
    sbatch = f"""#!/bin/bash
#SBATCH --job-name=dsv41_b16_40l
#SBATCH --nodelist={cli.h20_node}
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time={cli.h20_time}
#SBATCH --output={H20_WORK}/h20_daemon.log
set -e
export PATH="$HOME/vllm-shared/prebuilt-venv/bin:/usr/local/cuda/bin:$PATH"
source "$HOME/vllm-shared/prebuilt-venv/bin/activate"
export PYTHONPATH="{H20_CODE}:{H20_CODE}/ref_inference:$PYTHONPATH"
cd {H20_CODE}
python3 -u dsv41_h20_vllm_daemon.py \\
  --ckpt "{H20_CKPT}" \\
  --gsm8k "{H20_GSM8K}" \\
  --work-dir "{H20_WORK}" \\
  --num-devices 4 \\
  --max-model-len 4096 \\
  --max-num-seqs 16
"""
    sb_local = RUN_DIR / "h20_daemon.sbatch"
    sb_local.write_text(sbatch, encoding="utf-8", newline="\n")
    r.push_file("h20", sb_local, f"{H20_WORK}/h20_daemon.sbatch")
    h20_jid = r.ssh_exec("h20", f"sbatch --parsable {H20_WORK}/h20_daemon.sbatch").strip()
    print(f"[Orchestrator] Submitted H20 real-vLLM daemon job {h20_jid} ({cli.h20_node}, 4x H20-3e)", flush=True)

    # 2. Launch standalone pure-PyTorch Ascend 950DT 40-layer LoRA Trainer daemon (ZERO vLLM/vLLM-Ascend!)
    if not cli.reuse_950:
        launch_950 = f"""set -e
cd {N950_CODE}
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="{N950_CODE}:{N950_CODE}/ref_inference"
nohup python3 -u dsv41_950_pytorch_trainer_daemon.py \\
  --ckpt "{N950_CKPT}" \\
  --work-dir "{N950_WORK}" \\
  --num-devices 8 \\
  --train-micro-batch {cli.train_micro_batch} \\
  --lr 1.5e-4 > {N950_WORK}/n950_daemon.log 2>&1 < /dev/null &
sleep 1
pgrep -f dsv41_950_pytorch_trainer_daemon.py
"""
        n950_pid = r.docker_exec_950(n950_target, launch_950, retries=2, timeout=30).strip()
        print(
            f"[Orchestrator] Launched 950 pure-PyTorch 40-layer trainer daemon PID={n950_pid} "
            f"({n950_target}={r.N950_HOSTS[n950_target]}, 8x 950DT, ZERO vLLM-Ascend)",
            flush=True,
        )
    else:
        print(f"[Orchestrator] Reusing already-ready Ascend 950DT pure-PyTorch daemon on {n950_target}!", flush=True)

    step_results: list[dict] = []
    try:
        wait_remote_file("h20", f"{H20_WORK}/h20_ready.json", "H20 vLLM ready", timeout_s=900, h20_jid=h20_jid)
        r.pull_file("h20", f"{H20_WORK}/h20_ready.json", RUN_DIR / "h20_ready.json")
        h20_ready = json.loads((RUN_DIR / "h20_ready.json").read_text())
        print(f"[Orchestrator] H20 READY: {h20_ready}", flush=True)
        n950_ready: dict | None = None

        # --- Execute RL Step 0 and RL Step 1: batch_size=16 (4 prompts x 4), max_new_tokens=2048 ---
        step_configs = [
            {
                "step": 0,
                "prompt_indices": list(range(0, 4)),
                "group_size": 4,
                "max_new_tokens": 2048,
                "temperature": 0.7,
                "top_p": 0.95,
                "seed": 1000,
            },
            {
                "step": 1,
                "prompt_indices": list(range(4, 8)),
                "group_size": 4,
                "max_new_tokens": 2048,
                "temperature": 0.7,
                "top_p": 0.95,
                "seed": 2000,
            },
        ]
        prev_lora_h20_path: str | None = None

        for cfg in step_configs:
            step = cfg["step"]
            print(f"\n==================== RL STEP {step} (B=16, 40-layer LoRA, max_tokens=2048) ====================", flush=True)

            cmd_h20 = dict(cfg)
            cmd_h20["lora_path"] = prev_lora_h20_path
            cmd_local = RUN_DIR / f"cmd_step_{step:03d}.json"
            cmd_local.write_text(json.dumps(cmd_h20, indent=2), encoding="utf-8")
            r.push_file("h20", cmd_local, f"{H20_WORK}/cmd_step_{step:03d}.json")

            if n950_ready is None:
                wait_remote_file(n950_target, f"{N950_WORK}/n950_ready.json", "950 pure-PyTorch trainer ready", timeout_s=900)
                r.pull_file(n950_target, f"{N950_WORK}/n950_ready.json", RUN_DIR / "n950_ready.json")
                n950_ready = json.loads((RUN_DIR / "n950_ready.json").read_text())
                print(f"[Orchestrator] 950 READY: {n950_ready}", flush=True)
                assert n950_ready["vllm_used"] is False and n950_ready["vllm_ascend_used"] is False
                assert h20_ready["base_weights_sha256"] == n950_ready["base_weights_sha256"]

            wait_remote_file(
                "h20",
                f"{H20_WORK}/rollout_step_{step:03d}.json",
                f"H20 Step {step} rollout (B=16, 2K)",
                timeout_s=5400,
                h20_jid=h20_jid,
            )
            rollout_local = RUN_DIR / f"rollout_step_{step:03d}.json"
            r.pull_file("h20", f"{H20_WORK}/rollout_step_{step:03d}.json", rollout_local)
            ro_meta = json.loads(rollout_local.read_text())
            if step == 1:
                print(f"[Orchestrator] Step 1 H20 rollout complete; releasing H20 job {h20_jid} early.", flush=True)
                r.ssh_exec("h20", f"touch {H20_WORK}/stop.flag || true; sleep 1; scancel {h20_jid} || true", retries=3, timeout=30)
            rollout_sha = r.push_file(n950_target, rollout_local, f"{N950_WORK}/rollout_step_{step:03d}.json")
            print(
                f"[Relay Step {step}] H20 -> PC -> 950 B={ro_meta['batch_size']} total_gen_tokens={ro_meta['total_gen_tokens']} "
                f"len(min/mean/max)={ro_meta['min_gen_len']}/{ro_meta['mean_gen_len']}/{ro_meta['max_gen_len']} "
                f"gen_s={ro_meta['gen_s']}s sha256={rollout_sha[:16]}",
                flush=True,
            )

            tcmd = {
                "step": step,
                "rollout_path": f"{N950_WORK}/rollout_step_{step:03d}.json",
                "train_micro_batch": cli.train_micro_batch,
            }
            tcmd_local = RUN_DIR / f"train_cmd_step_{step:03d}.json"
            tcmd_local.write_text(json.dumps(tcmd, indent=2), encoding="utf-8")
            r.push_file(n950_target, tcmd_local, f"{N950_WORK}/train_cmd_step_{step:03d}.json")

            wait_remote_file(
                n950_target,
                f"{N950_WORK}/step_{step:03d}_result.json",
                f"950 Step {step} pure-PyTorch 40L train (B=16, 2K)",
                timeout_s=7200,
            )
            res_local = RUN_DIR / f"step_{step:03d}_result.json"
            r.pull_file(n950_target, f"{N950_WORK}/step_{step:03d}_result.json", res_local)
            res = json.loads(res_local.read_text())

            lora_local = RUN_DIR / f"lora_step_{step:03d}.safetensors"
            r.pull_file(n950_target, f"{N950_WORK}/lora_step_{step:03d}.safetensors", lora_local)
            step_results.append(res)

            tm = res["train"]
            print(
                f"[STEP {step} VERIFIED] B={res['batch_size']} tokens={res['total_tokens']} "
                f"len(min/mean/max)={res['min_gen_len']}/{res['mean_gen_len']}/{res['max_gen_len']} "
                f"train_vs_rollout_bit_diffs={tm['train_vs_rollout_bit_diffs']} "
                f"ratio_max_err={tm['train_pre_update_ratio_max_abs_err']} "
                f"logp_max_abs_diff={res['logp_max_abs_diff']} "
                f"rollout_probs_diff_max={res['rollout_probs_diff_max']} ppo_kl={res['ppo_kl']} | "
                f"layers_nonzero_grad={tm['layers_with_nonzero_grad']}/{tm['lora_num_layers']} "
                f"layers_nonzero_B={tm['layers_with_nonzero_lora_b']}/{tm['lora_num_layers']} | "
                f"exact_acc={res['mean_exact_acc']} reward={res['mean_reward']} | "
                f"grad_norm={tm['grad_norm']} lora_B_l2={tm['lora_B_l2_norm']} "
                f"fwd_s={tm['fwd_s']} bwd_s={tm['bwd_s']} train_s={tm['train_s']} "
                f"weights_changed={res['weights_changed']}",
                flush=True,
            )

            assert res["batch_size"] == 16
            assert res["vllm_used"] is False and res["vllm_ascend_used"] is False
            assert res["bit_diffs"] == 0, f"Step {step} bit_diffs={res['bit_diffs']} != 0"
            assert res["logp_max_abs_diff"] == 0.0
            assert res["rollout_probs_diff_max"] == 0.0
            assert res["ppo_kl"] == 0.0
            assert tm["train_vs_rollout_bit_diffs"] == 0
            assert tm["train_vs_rollout_logp_max_abs_diff"] == 0.0
            assert tm["train_pre_update_ratio_max_abs_err"] == 0.0
            assert tm["train_pre_update_clip_frac"] == 0.0
            assert tm["lora_num_layers"] == 40
            assert tm["lora_num_pairs"] == 160
            assert tm["layers_with_nonzero_grad"] == 40
            assert tm["layers_with_nonzero_lora_b"] == 40
            assert res["weights_changed"] is True
            assert tm["grad_norm"] > 0.0
            assert tm["lora_B_l2_norm"] > 0.0

            if step == 0:
                h20_lora_remote = f"{H20_WORK}/lora_step_{step:03d}.safetensors"
                lora_file_sha = r.push_file("h20", lora_local, h20_lora_remote)
                print(
                    f"[Relay Step {step}] 950 -> PC -> H20 lora_step_{step:03d}.safetensors file_sha256={lora_file_sha[:16]}",
                    flush=True,
                )
                prev_lora_h20_path = h20_lora_remote

        summary = {
            "model": "DeepSeek-V4.1-Flash-1017",
            "dataset": "GSM8K (train.jsonl)",
            "rollout_runtime": f"vLLM {h20_ready['vllm_version']} (4x NVIDIA H20-3e)",
            "trainer_runtime": f"Pure PyTorch {n950_ready['torch_version']} + torch_npu {n950_ready['torch_npu_version']} (8x Huawei Ascend 950DT, ZERO vLLM-Ascend)",
            "lora_scope": "All 40 layers (layers 0..39, 160 LoRA pairs, 4,935,680 FP32 params)",
            "batch_size": 16,
            "prompt_batch_size": 4,
            "group_size": 4,
            "max_new_tokens": 2048,
            "quantization_path": "Scheme-1 Native Quantized (FP4 routed experts + FP8 dense + UE8M0 + zero-copy mmap Engram)",
            "h20_ready": h20_ready,
            "n950_ready": n950_ready,
            "steps": step_results,
            "all_steps_zero_bit_diff": all(
                s["bit_diffs"] == 0
                and s["logp_max_abs_diff"] == 0.0
                and s["train"]["train_vs_rollout_bit_diffs"] == 0
                and s["train"]["train_pre_update_ratio_max_abs_err"] == 0.0
                and s["train"]["layers_with_nonzero_grad"] == 40
                for s in step_results
            ),
            "step0_to_step1_weights_updated": (
                len(step_results) >= 2
                and step_results[1]["weights_sha256_before"] == step_results[0]["weights_sha256_after"]
                and step_results[1]["weights_sha256_before"] != step_results[0]["weights_sha256_before"]
            ),
        }
        (RUN_DIR / "summary_2steps_b16_40l.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n==================== 2-STEP B=16 FULL-40-LAYER PURE-PYTORCH GRPO COMPLETE ====================", flush=True)
        print(
            json.dumps(
                {
                    "batch_size": 16,
                    "max_new_tokens": 2048,
                    "lora_layers": 40,
                    "vllm_ascend_used": False,
                    "all_steps_zero_bit_diff": summary["all_steps_zero_bit_diff"],
                    "step0_to_step1_weights_updated": summary["step0_to_step1_weights_updated"],
                    "step0_tokens": step_results[0]["total_tokens"],
                    "step0_bit_diffs": step_results[0]["bit_diffs"],
                    "step0_layers_nonzero_grad": step_results[0]["train"]["layers_with_nonzero_grad"],
                    "step1_tokens": step_results[1]["total_tokens"],
                    "step1_bit_diffs": step_results[1]["bit_diffs"],
                    "step1_layers_nonzero_grad": step_results[1]["train"]["layers_with_nonzero_grad"],
                },
                indent=2,
            ),
            flush=True,
        )

    finally:
        print("[Cleanup] Stopping H20 Slurm job and Ascend 950 pure-PyTorch daemon...", flush=True)
        try:
            r.ssh_exec("h20", f"touch {H20_WORK}/stop.flag || true; sleep 2; scancel {h20_jid} || true", retries=3, timeout=30)
        except Exception as e:
            print(f"[Cleanup H20 warn] {e}", flush=True)
        try:
            r.ssh_exec(n950_target, f"touch {N950_WORK}/stop.flag || true", retries=3, timeout=30)
            r.docker_exec_950(n950_target, "sleep 2; pkill -f dsv41_950_pytorch_trainer_daemon.py || true", retries=2, timeout=30)
        except Exception as e:
            print(f"[Cleanup 950 warn] {e}", flush=True)


if __name__ == "__main__":
    main()
