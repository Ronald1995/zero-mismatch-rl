# Qwen3-30B-A3B: Cross-Architecture Zero-Mismatch RL (NVIDIA H20 <-> Huawei Ascend 910C/A3)

Cross-architecture RL rollout-trainer bitwise alignment (`logp diff = 0`, `bit_diffs = 0`, `ppo_kl = 0.0`)
between **NVIDIA H20-3e** (Rollout, `vllm 0.31.0` / DP=4) and **Huawei Ascend 910C/A3** (`Ascend910_9382`,
PP=4 Trainer) on **Qwen3-30B-A3B** (48-layer MoE, 128 experts, top-8) and **Qwen3-0.6B**.

## Acceptance Evidence (Audited in `manifest.json`)

1. **Operator Parity (`C2_C4_24_ops`)**: `24 / 24` canonical operators SHA-256 bit-identical (`0` bit diffs) across H20 and Ascend 910C/A3.
2. **Long-Context Stress Test (`2K prompt + 2K response`, `batch_size = 16`, `32,768` response tokens)**:
   - Native kernels baseline: **`29,167 / 32,768` bit diffs**, `logp_max_abs_diff = 1.1154`, `rollout_probs_diff_max = 0.4645`, `ppo_kl = 5.68e-4` (first mismatch at `layer_00`).
   - Canonical XArch kernels: **`0 / 32,768` bit diffs**, `logp_max_abs_diff = 0.0`, `rollout_probs_diff_max = 0.0`, `ppo_kl = 0.0`, **`49 / 49` layer hashes matched**, and `0` H20 same-device prefill-vs-decode diffs.
3. **100-Step GSM8K GRPO End-to-End Closed Loop (`B = 16`, `75,140` verified tokens)**:
   - **`100 / 100` RL steps** with **`0` bit diffs**, `max_logp_abs_diff = 0.0`, `max_rollout_probs_diff = 0.0`, `max_ppo_kl = 0.0`.
   - `84` active LoRA weight updates (`85` distinct merged weight states), `100%` `weights_sha256` match across H20 and A3, average compact XOR+zlib delta payload `753.2 KB/step`.
   - Held-out GSM8K `test(32)` exact-match accuracy climbed from **`34.38%` (Step 0) -> `78.13%` (peak at Step 50) -> `62.50%` (Step 100)**, format compliance `34.38% -> 100.0%`.
