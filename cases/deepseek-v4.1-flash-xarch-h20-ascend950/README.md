# DeepSeek-V4.1-Flash-1017: Cross-Vendor Bitwise-Identical RL (NVIDIA H20-3e <-> Huawei Ascend 950DT)

- **Rollout**: `4x NVIDIA H20-3e` (`141 GiB HBM3e/GPU`), `vLLM 0.31.0`
- **Verification & Training**: `8x Huawei Ascend 950DT` (`950DT_9582`, `96 GiB HBM/NPU`), `vLLM 0.30.0` + `vLLM-Ascend` V2 ModelRunner + Canonical-Forward / Native-BF16-Backward GRPO LoRA Trainer (layers `35..39`, `r=4`, `alpha=16`, `616,960` params, FP32 AdamW)
- **Quantization Path**: Scheme-1 Native Quantized (FP4 routed experts + FP8 dense + UE8M0 scales + POSIX `mmap` Engram)

## Verified Gates (`manifest.json`)

| Gate | Scope | Verified Tokens | Verify Mismatches | Train-Forward vs. Rollout Mismatches | `train_pre_update_ratio_max_abs_err` | `ppo_kl` (Schulman) |
|---|---|---:|---:|---:|---:|---:|
| Gate 1 | 20/20 Scheme-1 ops | — | **0** | — | — | — |
| Gate 2 | 40/40 layers + full-vocab logits/logprobs | 8 | **0** | — | — | — |
| Gate 3 | 2-step GRPO (`B=4, max=16`) | 128 | **0** | — | — | **0.0** |
| **Gate 4 Step 0** | GRPO (`B=32, max_new_tokens=2048`, obs `44..171`) | **3,325** | **0** | **0** | **0.0** | **0.0** |
| **Gate 4 Step 1** | GRPO post-LoRA sync (`B=32, max=2048`, obs `77..261`) | **5,090** | **0** | **0** | **0.0** | **0.0** |

Total Gate 4 verified tokens: **8,415** (`0 / 8,415` mismatches across H20 rollout == 950DT verifier == 950DT differentiable training forward; exact `ratio == 1.0` and `clip_frac == 0.0` before both optimizer steps; live LoRA weight transitions `943da167... -> b237210a... -> b0d60555...`).
