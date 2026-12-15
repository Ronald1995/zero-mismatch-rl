"""Programmatic audit & manifest update for DeepSeek-V4.1-Flash-1017 B=32 max_tokens=2048 2-step GSM8K GRPO."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

BASE = Path(r"c:\Users\liurong\Desktop\PythonProject\zero-mismatch-rl\outputs\xarch_h20_950_dsv41")
RUN = BASE / "grpo_2steps_b32_2k_run"
sys.path.insert(0, str(BASE))
import relay950 as r


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    summary = json.loads((RUN / "summary_2steps_b32_2k.json").read_text())
    r0 = json.loads((RUN / "rollout_step_000.json").read_text())
    r1 = json.loads((RUN / "rollout_step_001.json").read_text())
    s0 = json.loads((RUN / "step_000_result.json").read_text())
    s1 = json.loads((RUN / "step_001_result.json").read_text())

    assert summary["batch_size"] == 32
    assert summary["max_new_tokens"] == 2048
    assert r0["engine"] == "vllm" and r1["engine"] == "vllm"
    assert s0["verify_engine"] == "vllm-ascend" and s1["verify_engine"] == "vllm-ascend"
    assert r0["batch_size"] == 32 and r1["batch_size"] == 32
    assert len(r0["trajectories"]) == 32 and len(r1["trajectories"]) == 32
    assert r0["weights_sha256"] == s0["weights_sha256_before"]
    assert s0["weights_sha256_after"] != s0["weights_sha256_before"]
    assert r1["weights_sha256"] == s0["weights_sha256_after"] == s1["weights_sha256_before"]
    assert s1["weights_sha256_after"] != s1["weights_sha256_before"]

    for step_idx, st in [(0, s0), (1, s1)]:
        assert st["batch_size"] == 32
        assert st["bit_diffs"] == 0
        assert st["logp_max_abs_diff"] == 0.0
        assert st["rollout_probs_diff_max"] == 0.0
        assert st["ppo_kl"] == 0.0
        assert st["train"]["train_vs_rollout_bit_diffs"] == 0
        assert st["train"]["train_vs_verify_bit_diffs"] == 0
        assert st["train"]["train_vs_rollout_logp_max_abs_diff"] == 0.0
        assert st["train"]["train_vs_rollout_rollout_probs_diff_max"] == 0.0
        assert st["train"]["train_vs_rollout_ppo_kl"] == 0.0
        assert st["train"]["train_pre_update_ratio_max_abs_err"] == 0.0
        assert st["train"]["train_pre_update_clip_frac"] == 0.0
        assert st["weights_changed"] is True
        assert st["train"]["grad_norm"] > 0.0
        assert st["train"]["lora_B_l2_norm"] > 0.0

    # Update manifest.json with the new B=32 max_tokens=2048 strictly-aligned run
    manifest_path = BASE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["inference_cluster"]["load_s"] = summary["h20_ready"]["load_s"]
    manifest["training_cluster"]["load_s"] = summary["n950_ready"]["load_s"]
    manifest["training_cluster"]["trainer"] = (
        "Ascend 950DT Canonical-Forward / Native-BF16-Backward GRPO LoRA "
        "(layers 35..39, r=4, alpha=16, 20 pairs = 616,960 params, FP32 AdamW)"
    )
    b32_artifacts = [
        RUN / "summary_2steps_b32_2k.json",
        RUN / "rollout_step_000.json",
        RUN / "rollout_step_001.json",
        RUN / "step_000_result.json",
        RUN / "step_001_result.json",
        RUN / "lora_step_000.safetensors",
        RUN / "lora_step_001.safetensors",
    ]
    for p in b32_artifacts:
        manifest["artifacts"][str(p.relative_to(BASE)).replace("\\", "/")] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    def _pack_step(st: dict, ro: dict) -> dict:
        tr = st["train"]
        return {
            "weights_sha256_before": st["weights_sha256_before"],
            "weights_sha256_after": st["weights_sha256_after"],
            "batch_size": st["batch_size"],
            "tokens": st["total_tokens"],
            "min_mean_max_len": [st["min_gen_len"], st["mean_gen_len"], st["max_gen_len"]],
            "bit_diffs": st["bit_diffs"],
            "logp_max_abs_diff": st["logp_max_abs_diff"],
            "rollout_probs_diff_max": st["rollout_probs_diff_max"],
            "ppo_kl": st["ppo_kl"],
            "train_vs_rollout_bit_diffs": tr["train_vs_rollout_bit_diffs"],
            "train_vs_verify_bit_diffs": tr["train_vs_verify_bit_diffs"],
            "train_vs_rollout_logp_max_abs_diff": tr["train_vs_rollout_logp_max_abs_diff"],
            "train_vs_rollout_rollout_probs_diff_max": tr["train_vs_rollout_rollout_probs_diff_max"],
            "train_vs_rollout_ppo_kl": tr["train_vs_rollout_ppo_kl"],
            "train_pre_update_ratio_max_abs_err": tr["train_pre_update_ratio_max_abs_err"],
            "train_pre_update_clip_frac": tr["train_pre_update_clip_frac"],
            "mean_exact_acc": st["mean_exact_acc"],
            "mean_reward": st["mean_reward"],
            "grad_norm": tr["grad_norm"],
            "lora_B_l2_norm": tr["lora_B_l2_norm"],
            "lora_sha256": tr["lora_sha256"],
            "gen_s_h20": ro["gen_s"],
            "verify_s_950": st["verify_s"],
            "train_s_950": tr["train_s"],
        }

    manifest["gate4_2step_grpo_b32_max2k"] = {
        "batch_size": 32,
        "prompt_batch_size": 8,
        "group_size": 4,
        "max_new_tokens": 2048,
        "max_model_len": 4096,
        "ppo_kl_estimator": "schulman_nonnegative (mean(exp(delta) - delta - 1))",
        "trainer_forward_mode": "canonical_xarch_forward + native_bf16_backward",
        "total_verified_tokens": s0["total_tokens"] + s1["total_tokens"],
        "step_0": _pack_step(s0, r0),
        "step_1": _pack_step(s1, r1),
        "all_steps_zero_bit_diff": True,
        "all_steps_train_forward_zero_bit_diff": True,
        "step0_to_step1_weights_updated": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("B=32 MAX_2K AUDIT PASSED! Updated:", manifest_path)
    print(json.dumps(manifest["gate4_2step_grpo_b32_max2k"], indent=2))

    print("\n=== Cluster Cleanup Verification ===")
    print("H20 squeue --me:", repr(r.ssh_exec("h20", "squeue --me -h", retries=3, timeout=30).strip()))
    print("950 n0 npu-smi processes:\n" + r.ssh_exec("n0", "npu-smi info | tail -n 20", retries=2, timeout=20))


if __name__ == "__main__":
    main()
