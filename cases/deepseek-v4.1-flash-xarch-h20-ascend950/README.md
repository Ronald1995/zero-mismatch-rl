# DeepSeek-V4.1-Flash-1017: Cross-Architecture Zero-Mismatch RL (NVIDIA H20 <-> Huawei Ascend 950DT)

Cross-architecture RL rollout-trainer bitwise alignment (`logp diff = 0`, `bit_diffs = 0`, `ppo_kl = 0.0`)
between **NVIDIA H20-3e** running **vLLM** (`vllm 0.31.0`) and **Huawei Ascend 950DT_9582** running
**vLLM-Ascend** (`vllm 0.30.0` + `vllm-ascend`, V2 ModelRunner) with native-BF16 Ascend 950DT GRPO LoRA
training, preserving the release **Scheme-1 native quantized checkpoint** (`475.3 GiB`, 48 shards:
FP4-E2M1 routed experts + FP8-E4M3fn dense projections + UE8M0 block scales + zero-copy POSIX `mmap` Engram).

## What was made exact

1. **Canonical 0-SFU / 0-Div / 0-Sqrt IEEE-754 Primitives (`dsv41_xarch_ops.py`)**
   - Eliminates cross-vendor transcendental and FMA divergence (`exp`, `log`, `rcp`, `rsqrt`, `sqrt`,
     `sigmoid`, `softplus`, `silu`, `rmsnorm(eps=1e-20)`, `log_softmax`, 20-iter Hyper-Connections Sinkhorn).
   - Fixed-order pairwise binary-tree reductions (`tree_sum`, `tree_max`) with exact `+0.0` canonicalization.
2. **Exact Hardware INT8 -> INT32 Ozaki-I GEMM + Scheme-1 Native Quantization**
   - Exploits the exact mathematical property that FP4-E2M1 (1 mantissa bit) and FP8-E4M3fn (3 mantissa bits)
     multiplied by power-of-2 `UE8M0` scales are **0-ULP exact** in BF16 (7 mantissa bits).
   - Uses `torch._int_mm` (H20 TensorCore, with zero-FMA PTX CUDA Triton slice/reconstruct & fused
     `FP4-to-Ozaki` kernels) and `torch_npu.npu_quant_matmul(..., output_dtype=torch.int32)` (Ascend 950DT
     Da Vinci Cube) for 0-bit-diff matrix multiplication across architectures.
   - Dense projections and `lm_head` are pre-packed once at load time (`0.32 ms` on H20 / `1.43 ms` on 950DT
     for `[32, 5120] @ [8192, 5120]^T`).
3. **Batch-Invariant & Prefill==Decode Sparse Attention + Ragged Batching**
   - Deterministic tie-free left-packing of valid (`>= 0`) window+compressed indices combined with exact
     `+0.0`-invariance of pairwise `tree_sum` eliminates per-token loops while maintaining bitwise Prefill == Decode
     identity at `S > index_topk` (verified at `S = 700, K_sel = 640`).
   - True ragged batching (`B = 32+`) executes all dense, HC, Engram, MoE routing, 384 FP4 experts, and
     `lm_head` projections once across all active tokens while isolating per-request KV/Compressor/Indexer/EngramHash state.
4. **Non-Invasive Real `vllm` & `vllm-ascend` Plugin (`vllm_xarch_dsv41_plugin.py`)**
   - Registers `XArchDeepseekV41ForCausalLM` into `ModelRegistry` (pinned against `vllm_ascend`'s lazy
     `register_model()` hook) and redirects both V1 (`Sampler.compute_logprobs`) and V2
     (`vllm.v1.worker.gpu.sample.logprob.compute_token_logprobs`,
     `vllm_ascend.worker.v2.sample.logprob.compute_token_logprobs`) to `log_softmax_xarch`.
   - Zero-copy `mmap` Engram loads the `189.1 GiB` N-gram tables in `0.001s` with `0 GiB` HBM.

## Acceptance Evidence (Audited in `manifest.json`)

- **Gate 1 (20/20 Scheme-1 Operators, H20 vs Ascend 950DT)**: `20 / 20` SHA-256 bit-identical (`0` bit diffs),
  including `packed_ozaki_b32`, `fused_fp4_gate_up`, and `sparse_attn_S700` (`> index_topk=512`).
- **Gate 2 (Full 40-Layer Model, `4x H20e` vs `8x Ascend 950DT`)**:
  - `40 / 40` layer hidden-state SHA-256 hashes matched identically (`base_weights_sha256 = 8a5fbdd58c580455...`).
  - Full-vocab FP32 logits (`8 x 129,280`) & logprobs SHA-256 bit-identical (`91e657d1afc877fd...` / `08465fa2b47da5bc...`).
  - Prefill == Decode: `0` bit diffs on both H20 and Ascend 950DT.
  - Native H20 `vllm` fidelity oracle: `8 / 8` greedy GSM8K tokens identical (`' Natalia sold 48/2 ='`).
- **Gate 3 & Gate 4 (End-to-End 2-Step GSM8K GRPO Closed Loop, Real `vllm` <-> Real `vllm-ascend` + 950DT LoRA Trainer)**:

| Run | Batch Size | Max Gen Len | Step | Verified Tokens | `bit_diffs` | `logp_max_abs_diff` | `rollout_probs_diff_max` | `ppo_kl` | GSM8K `exact_acc` | 950 `grad_norm` | Weights Synced |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Gate 3 (`B=4`) | 4 (`2x2`) | 16 | Step 0 | 64 | **0** | **0.0** | **0.0** | **0.0** | — | `0.122042` | `943da167 -> 44e70638` |
| Gate 3 (`B=4`) | 4 (`2x2`) | 16 | Step 1 | 64 | **0** | **0.0** | **0.0** | **0.0** | — | `0.081187` | `44e70638 -> e2ef2e15` |
| **Gate 4 (`B=32, 2K`)** | **32 (`8x4`)** | **2048** | **Step 0** | **3,325** | **0** | **0.0** | **0.0** | **0.0** | **87.50%** | `0.008679` | `943da167 -> 6484967b` |
| **Gate 4 (`B=32, 2K`)** | **32 (`8x4`)** | **2048** | **Step 1** | **5,189** | **0** | **0.0** | **0.0** | **0.0** | **90.62%** | `0.006890` | `6484967b -> 528d2c1b` |

## Known Limits

- Training updates LoRA adapters (`r=4, alpha=16`, 20 pairs = `616,960` params) on top 5 layers (`35..39`) resident on `npu:7`,
  reusing exact Layer-34 activations captured by `vllm-ascend` during the `old_logprobs` verification pass (`impl=vllm` pattern).
- Cross-cluster weight and rollout transfer uses a SHA-256 verified file relay (no reverse SSH tunnels).
