"""Programmatic audit & manifest generator for DeepSeek-V4.1-Flash-1017 B=16 max_tokens=2048 40-layer Pure-PyTorch GRPO."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

BASE = Path(r"c:\Users\liurong\Desktop\PythonProject\zero-mismatch-rl\outputs\xarch_h20_950_dsv41")
RUN = BASE / "grpo_2steps_b16_40l_run"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    summary = json.loads((RUN / "summary_2steps_b16_40l.json").read_text(encoding="utf-8"))
    r0 = json.loads((RUN / "rollout_step_000.json").read_text(encoding="utf-8"))
    r1 = json.loads((RUN / "rollout_step_001.json").read_text(encoding="utf-8"))
    s0 = json.loads((RUN / "step_000_result.json").read_text(encoding="utf-8"))
    s1 = json.loads((RUN / "step_001_result.json").read_text(encoding="utf-8"))

    assert summary["batch_size"] == 16
    assert summary["max_new_tokens"] == 2048
    assert r0["engine"] == "vllm" and r1["engine"] == "vllm"
    assert s0["trainer_engine"] == "pure-pytorch-torch_npu" and s1["trainer_engine"] == "pure-pytorch-torch_npu"
    assert s0["vllm_used"] is False and s0["vllm_ascend_used"] is False
    assert s1["vllm_used"] is False and s1["vllm_ascend_used"] is False
    assert r0["batch_size"] == 16 and r1["batch_size"] == 16
    assert len(r0["trajectories"]) == 16 and len(r1["trajectories"]) == 16
    assert r0["weights_sha256"] == s0["weights_sha256_before"]
    assert s0["weights_sha256_after"] != s0["weights_sha256_before"]
    assert r1["weights_sha256"] == s0["weights_sha256_after"] == s1["weights_sha256_before"]
    assert s1["weights_sha256_after"] != s1["weights_sha256_before"]

    for st in (s0, s1):
        tr = st["train"]
        assert st["batch_size"] == 16
        assert st["bit_diffs"] == 0
        assert st["logp_max_abs_diff"] == 0.0
        assert st["rollout_probs_diff_max"] == 0.0
        assert st["ppo_kl"] == 0.0
        assert tr["train_vs_rollout_bit_diffs"] == 0
        assert tr["train_vs_rollout_logp_max_abs_diff"] == 0.0
        assert tr["train_vs_rollout_rollout_probs_diff_max"] == 0.0
        assert tr["train_vs_rollout_ppo_kl"] == 0.0
        assert tr["train_pre_update_ratio_max_abs_err"] == 0.0
        assert tr["train_pre_update_clip_frac"] == 0.0
        assert tr["lora_num_layers"] == 40
        assert tr["lora_num_pairs"] == 160
        assert tr["lora_num_params"] == 4935680
        assert tr["layers_with_nonzero_grad"] == 40
        assert tr["layers_with_nonzero_lora_b"] == 40
        assert st["weights_changed"] is True
        assert tr["grad_norm"] > 0.0
        assert tr["lora_B_l2_norm"] > 0.0

    manifest_path = BASE / "manifest.json"
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def _pack_step(st: dict, ro: dict) -> dict:
        tr = st["train"]
        lgn = tr["layer_grad_norms"]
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
            "train_vs_rollout_logp_max_abs_diff": tr["train_vs_rollout_logp_max_abs_diff"],
            "train_vs_rollout_rollout_probs_diff_max": tr["train_vs_rollout_rollout_probs_diff_max"],
            "train_vs_rollout_ppo_kl": tr["train_vs_rollout_ppo_kl"],
            "train_pre_update_ratio_max_abs_err": tr["train_pre_update_ratio_max_abs_err"],
            "train_pre_update_clip_frac": tr["train_pre_update_clip_frac"],
            "lora_num_layers": tr["lora_num_layers"],
            "lora_num_pairs": tr["lora_num_pairs"],
            "lora_num_params": tr["lora_num_params"],
            "layers_with_nonzero_grad": tr["layers_with_nonzero_grad"],
            "layers_with_nonzero_lora_b": tr["layers_with_nonzero_lora_b"],
            "sample_layer_grad_norms": {
                "layer_00": lgn["layer_00"],
                "layer_01_engram": lgn["layer_01"],
                "layer_14_engram": lgn["layer_14"],
                "layer_20_candidate": lgn["layer_20"],
                "layer_39": lgn["layer_39"],
            },
            "mean_exact_acc": st["mean_exact_acc"],
            "mean_reward": st["mean_reward"],
            "grad_norm": tr["grad_norm"],
            "lora_B_l2_norm": tr["lora_B_l2_norm"],
            "lora_sha256": tr["lora_sha256"],
            "gen_s_h20": ro["gen_s"],
            "fwd_s_950": tr["fwd_s"],
            "bwd_s_950": tr["bwd_s"],
            "train_s_950": tr["train_s"],
        }

    gate_artifacts = [
        BASE / "ops_parity_h20_vs_950.json",
        BASE / "verify_40l_h20.json",
        BASE / "verify_40l_950.json",
        RUN / "h20_ready.json",
        RUN / "n950_ready.json",
        RUN / "summary_2steps_b16_40l.json",
        RUN / "rollout_step_000.json",
        RUN / "rollout_step_001.json",
        RUN / "step_000_result.json",
        RUN / "step_001_result.json",
        RUN / "lora_step_000.safetensors",
        RUN / "lora_step_001.safetensors",
    ]
    artifacts = {
        str(p.relative_to(BASE)).replace("\\", "/"): {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in gate_artifacts
        if p.exists()
    }

    manifest = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "quantization_path": "Scheme-1 Native Quantized (FP4 routed experts + FP8 dense + UE8M0 + zero-copy POSIX mmap Engram)",
        "inference_cluster": {
            "node": "vllm-sgp-h20-03",
            "hardware": "4x NVIDIA H20-3e (141 GB HBM3e each)",
            "engine": f"vLLM {summary['h20_ready']['vllm_version']}",
            "load_s": summary["h20_ready"]["load_s"],
            "base_weights_sha256": summary["h20_ready"]["base_weights_sha256"],
        },
        "training_cluster": {
            "node": "177.2.21.1",
            "hardware": "8x Huawei Ascend 950DT (96 GB HBM each)",
            "engine": f"Standalone Pure PyTorch ({summary['n950_ready']['torch_version']} + torch_npu {summary['n950_ready']['torch_npu_version']})",
            "vllm_used": False,
            "vllm_ascend_used": False,
            "trainer": (
                "Standalone Pure-PyTorch Ascend 950DT Full-40-Layer Canonical-Forward / "
                "Single-NPU-Reverse-Backward GRPO LoRA Trainer "
                "(layers 0..39, r=4, alpha=16, 160 pairs = 4,935,680 FP32 params, per-device FP32 AdamW)"
            ),
            "load_s": summary["n950_ready"]["load_s"],
            "base_weights_sha256": summary["n950_ready"]["base_weights_sha256"],
        },
        "gate1_ops_parity": old_manifest.get("gate1_ops_parity", {}),
        "gate2_40layer_parity": old_manifest.get("gate2_40layer_parity", {}),
        "gate3_2step_grpo_b16_40layer_pure_pytorch": {
            "batch_size": 16,
            "prompt_batch_size": 4,
            "group_size": 4,
            "max_new_tokens": 2048,
            "max_model_len": 4096,
            "lora_scope": "all 40 transformer layers (0..39, 160 pairs, 4,935,680 params)",
            "trainer_runtime": "pure-pytorch-torch_npu (ZERO vLLM / vLLM-Ascend)",
            "ppo_kl_estimator": "schulman_nonnegative (mean(exp(delta) - delta - 1))",
            "trainer_forward_mode": "canonical_xarch_40l_forward + single_npu_reverse_bf16_backward",
            "total_verified_tokens": s0["total_tokens"] + s1["total_tokens"],
            "step_0": _pack_step(s0, r0),
            "step_1": _pack_step(s1, r1),
            "all_steps_zero_bit_diff": True,
            "all_steps_all_40_layers_active_grad": True,
            "step0_to_step1_weights_updated": True,
        },
        "artifacts": artifacts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"B=16 40-LAYER PURE-PYTORCH AUDIT PASSED! Verified {len(artifacts)} artifacts -> {manifest_path}")


if __name__ == "__main__":
    main()
