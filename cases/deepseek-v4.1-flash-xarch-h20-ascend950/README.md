# DeepSeek-V4.1-Flash-1017: Cross-Vendor Bitwise-Identical RL (NVIDIA H20-3e <-> Huawei Ascend 950DT)

- **Rollout**: `4x NVIDIA H20-3e` (`141 GiB HBM3e/GPU`), `vLLM 0.31.0`
- **Training**: `8x Huawei Ascend 950DT` (`950DT_9582`, `96 GiB HBM/NPU`), standalone pure PyTorch (`torch 2.10.0` + `torch_npu 2.10.0.post7`, **zero `vLLM` / `vLLM-Ascend` runtime on the training side**) running full-40-layer Canonical-Forward / Single-NPU-Reverse-Backward GRPO LoRA (`layers 0..39`, `r=4`, `alpha=16`, `160` pairs = `4,935,680` FP32 params, per-device FP32 AdamW)
- **Quantization Path**: Scheme-1 Native Quantized (FP4 routed experts + FP8 dense + UE8M0 scales + POSIX `mmap` Engram)

## Verified Gates (`manifest.json`)

| Gate | Scope | Verified Tokens | Train-Forward vs. Rollout Mismatches | Active LoRA Layers (Non-Zero Grad) | `ratio_max_err` | `ppo_kl` (Schulman) |
|---|---|---:|---:|---:|---:|---:|
| Gate 1 | 20/20 Scheme-1 ops | — | **0** | — | — | — |
| Gate 2 | 40/40 layers + full-vocab logits/logprobs | 8 | **0** | — | — | — |
| **Gate 3 Step 0** | Pure-PyTorch 40L GRPO (`B=16, max=2048`, obs `44..166`) | **1,540** | **0** | **40 / 40** | **0.0** | **0.0** |
| **Gate 3 Step 1** | Post live 40L LoRA sync (`B=16, max=2048`, obs `60..166`) | **1,926** | **0** | **40 / 40** | **0.0** | **0.0** |

Total verified RL tokens: **3,466** (`0 / 3,466` bitwise mismatches between H20 `vLLM 0.31.0` rollout and Ascend 950DT pure-PyTorch 40-layer training forward; exact `ratio == 1.0`, `clip_frac == 0.0`, `ppo_kl == 0.0`; non-zero gradients and updates across all `40 / 40` layers in both steps; live 160-pair LoRA weight transitions `943da167665e189b -> 694b2b3d80f0e3fe -> f0dea2dffbec6415`).
