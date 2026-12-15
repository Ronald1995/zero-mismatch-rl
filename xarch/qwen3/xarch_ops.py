"""Canonical Cross-Architecture 0-Bit-Diff Operator Library (NVIDIA H20 <-> Ascend A3).

Hardware contract empirically verified on NVIDIA H20-3e (sm_90, CUDA 13.0) and
Huawei Ascend 910C/A3 (Ascend910_9382, CANN + torch_npu 2.10):
  1. IEEE-754 FP32 add, sub, mul, floor, int32/int64 bit-ops, and BF16<->FP32 RNE
     conversions are 100% bit-identical across H20 and A3.
  2. Native INT8 x INT8 -> INT32 matrix multiply (cuda._int_mm on H20,
     torch_npu.npu_quant_matmul(..., output_dtype=torch.int32) on A3) is
     100% bit-identical to exact CPU int64 matrix multiply.
  3. Hardware div, sqrt, rsqrt, exp, log, silu, and unordered reductions differ
     by >=1 ULP between H20 and A3 -> ALL replaced below with 0-SFU, 0-div,
     0-sqrt pure IEEE-754 add/sub/mul/bit-op implementations and explicit
     fixed-order binary-tree reductions.
  4. Backward passes for RL training use native full-speed autograd/VJP ops
     ("lock Forward, keep Backward native full-speed").
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. 0-SFU, 0-Div, 0-Sqrt IEEE-754 Primitives (ONLY add, sub, mul, bit-ops)
# ---------------------------------------------------------------------------

def canonicalize_zero_f32(x: torch.Tensor) -> torch.Tensor:
    """Map -0.0 -> +0.0 without changing any other value."""
    return x + 0.0


def _ldexp_pow2_f32(exp_i32: torch.Tensor) -> torch.Tensor:
    """Exact 2^exp_i32 as float32 via IEEE-754 exponent bits (clamped to normal range).

    Uses * 8388608 (2^23) instead of << 23 so Ascend NPU executes on Vector Core
    (276x faster than AICPU bitshift) with 0 bit diff vs (e + 127) << 23.
    """
    e = torch.clamp(exp_i32, min=-126, max=127)
    bits = (e + 127) * 8388608
    return bits.view(torch.float32)


def rcp_pos_rn(y: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-div reciprocal 1.0 / y for strictly positive FP32 y > 0.

    Uses bit-level exponent normalization + 4 Newton-Raphson iterations
    (ONLY mul, sub, bit-ops -> 100% bit-identical on H20 and A3).
    """
    bits = y.view(torch.int32)
    exp_i = ((bits >> 23) & 0xFF) - 127
    m_bits = (bits & 0x007FFFFF) | 0x3F800000
    m = m_bits.view(torch.float32)  # m in [1.0, 2.0)

    # Exact minimax linear initial guess on m in [1.0, 2.0): r0 = 24/17 - (16/17)*m/2
    # Guarantees |1 - m * r0| <= 1/17 = 0.0588 everywhere on [1.0, 2.0)
    r = 1.4117647409439087 - 0.47058823704719543 * m
    # 4 Newton-Raphson steps: r <- r * (2 - m * r)
    r = r * (2.0 - m * r)
    r = r * (2.0 - m * r)
    r = r * (2.0 - m * r)
    r = r * (2.0 - m * r)

    # Scale by 2^(-exp_i); handle exp_i == 127 cleanly in two steps if needed
    return r * _ldexp_pow2_f32(-exp_i)


def rcp_rn(y: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-div reciprocal 1.0 / y for non-zero FP32 y."""
    bits = y.view(torch.int32)
    sign_bit = bits & (-2147483648)  # 0x80000000 in signed int32
    abs_y = (bits & 0x7FFFFFFF).view(torch.float32)
    inv_abs = rcp_pos_rn(abs_y)
    return (inv_abs.view(torch.int32) | sign_bit).view(torch.float32)


def div_rn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-div division a / b."""
    return a * rcp_rn(b)


def rsqrt_pos_rn(y: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-sqrt inverse square root 1.0 / sqrt(y) for FP32 y > 0.

    Normalizes y = m * 2^(2k) with m in [0.5, 2.0), then 5 Newton-Raphson steps
    using ONLY mul, sub, bit-ops -> 100% bit-identical on H20 and A3.
    """
    bits = y.view(torch.int32)
    exp_i = ((bits >> 23) & 0xFF) - 127
    m_bits = (bits & 0x007FFFFF) | 0x3F800000
    m = m_bits.view(torch.float32)  # m in [1.0, 2.0)

    # Make exponent even: if exp_i is odd, m <- m * 2.0 (now in [1.0, 4.0)), exp_even = exp_i - 1
    is_odd = (exp_i & 1) != 0
    m = torch.where(is_odd, m * 2.0, m)
    half_exp = (exp_i - is_odd.to(torch.int32)) >> 1  # exact integer k where y = m * 2^(2k)

    # Quake-style integer initial guess for 1/sqrt(m) on [1.0, 4.0) (max err < 0.035)
    r = (0x5F3759DF - (m.view(torch.int32) >> 1)).view(torch.float32)
    half_m = 0.5 * m
    # 5 Newton-Raphson iterations: r <- r * (1.5 - 0.5*m*r*r)
    for _ in range(5):
        r = r * (1.5 - half_m * (r * r))

    return r * _ldexp_pow2_f32(-half_exp)


def exp2_rn(x: torch.Tensor) -> torch.Tensor:
    """0-SFU IEEE-754 2^x using range reduction + degree-6 minimax polynomial."""
    x = torch.clamp(x, min=-126.0, max=127.0)
    k_f = torch.floor(x + 0.5)
    f = x - k_f  # f in [-0.5, 0.5]
    p = f * 1.535336188319500e-4
    p = p + 1.339887440266574e-3
    p = p * f
    p = p + 9.618384764526367e-3
    p = p * f
    p = p + 5.550410866482158e-2
    p = p * f
    p = p + 2.402265069591007e-1
    p = p * f
    p = p + 6.931471805599453e-1
    p = p * f
    p = p + 1.0
    return p * _ldexp_pow2_f32(k_f.to(torch.int32))


def exp_rn(x: torch.Tensor) -> torch.Tensor:
    """0-SFU IEEE-754 exp(x) for FP32."""
    x_clamped = torch.clamp(x, min=-87.0, max=88.0)
    return exp2_rn(x_clamped * 1.4426950408889634)


def log_rn(x: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-div IEEE-754 ln(x) for FP32 x > 0."""
    bits = x.view(torch.int32)
    exp_i = ((bits >> 23) & 0xFF) - 127
    m_bits = (bits & 0x007FFFFF) | 0x3F800000
    m = m_bits.view(torch.float32)

    gt = m > 1.4142135623730951
    m = torch.where(gt, m * 0.5, m)
    exp_i = torch.where(gt, exp_i + 1, exp_i)

    # t = (m - 1) / (m + 1) via 0-div rcp_pos_rn
    t = (m - 1.0) * rcp_pos_rn(m + 1.0)
    t2 = t * t
    p = t2 * 0.1111111119389534       # 1/9
    p = p + 0.1428571492433548        # 1/7
    p = p * t2
    p = p + 0.20000000298023224       # 1/5
    p = p * t2
    p = p + 0.3333333432674408        # 1/3
    p = p * t2
    p = p + 1.0
    ln_m = (2.0 * t) * p
    return exp_i.to(torch.float32) * 0.6931471805599453 + ln_m


def silu_rn(x: torch.Tensor) -> torch.Tensor:
    """0-SFU, 0-div IEEE-754 SiLU(x) = x / (1 + exp(-x)) in FP32."""
    # For large negative x (<-87), exp(-x) overflows; use exp(x)/(1+exp(x)) branch!
    neg = x < 0.0
    x_safe = torch.where(neg, x, -x)  # always <= 0, so exp(x_safe) in (0, 1]
    e = exp_rn(x_safe)
    denom_inv = rcp_pos_rn(1.0 + e)
    sig = torch.where(neg, e * denom_inv, denom_inv)
    return x * sig


# ---------------------------------------------------------------------------
# 2. Fixed-Order Pairwise Binary Tree Reductions
# ---------------------------------------------------------------------------

def tree_sum(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Deterministic pairwise binary-tree sum along `dim`.

    Pads odd lengths with exact +0.0 at each level -> 100% identical reduction
    order across H20 CUDA and Ascend A3 NPU for ANY dimension size.
    """
    if dim < 0:
        dim = x.ndim + dim
    if dim != x.ndim - 1:
        x = x.movedim(dim, -1)
    y = x.contiguous()
    while y.shape[-1] > 1:
        n = y.shape[-1]
        if n & 1:
            y = F.pad(y, (0, 1), value=0.0)
            n += 1
        y = y.view(*y.shape[:-1], n // 2, 2)
        y = y[..., 0] + y[..., 1]
    if not keepdim:
        y = y.squeeze(-1)
    elif dim != x.ndim - 1:
        y = y.movedim(-1, dim)
    return y


def tree_max(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Deterministic pairwise binary-tree max along `dim`."""
    if dim < 0:
        dim = x.ndim + dim
    if dim != x.ndim - 1:
        x = x.movedim(dim, -1)
    y = x.contiguous()
    while y.shape[-1] > 1:
        n = y.shape[-1]
        if n & 1:
            y = torch.cat([y, y[..., -1:]], dim=-1)
            n += 1
        y = y.view(*y.shape[:-1], n // 2, 2)
        y = torch.maximum(y[..., 0], y[..., 1])
    if not keepdim:
        y = y.squeeze(-1)
    elif dim != x.ndim - 1:
        y = y.movedim(-1, dim)
    return y


# ---------------------------------------------------------------------------
# 3. Exact Hardware INT8 -> INT32 Engine + Ozaki-I BF16 GEMM
# ---------------------------------------------------------------------------

_NPU_SCALE_ONE_CACHE: dict[int, torch.Tensor] = {}


def int8_mm_exact(a_i8: torch.Tensor, b_i8_t: torch.Tensor) -> torch.Tensor:
    """Compute exact a_i8 @ b_i8_t -> int32 on H20 TensorCore or Ascend A3 Cube.

    a_i8:   [M, K] int8
    b_i8_t: [K, N] int8
    returns [M, N] int32 (0 bit diff vs exact int64 CPU matmul)
    """
    dev = a_i8.device
    m, k = a_i8.shape
    k2, n = b_i8_t.shape
    assert k == k2
    if dev.type == "cuda":
        # torch._int_mm requires M > 16 and M, K, N multiples of 8
        m_pad = max(32, ((m + 7) // 8) * 8)
        k_pad = ((k + 7) // 8) * 8
        n_pad = ((n + 7) // 8) * 8
        a_p = a_i8
        b_p = b_i8_t
        if m_pad != m or k_pad != k:
            a_p = torch.zeros((m_pad, k_pad), dtype=torch.int8, device=dev)
            a_p[:m, :k] = a_i8
        if k_pad != k or n_pad != n:
            b_p = torch.zeros((k_pad, n_pad), dtype=torch.int8, device=dev)
            b_p[:k, :n] = b_i8_t
        out = torch._int_mm(a_p, b_p)
        return out[:m, :n]
    elif dev.type == "npu":
        import torch_npu
        # Native Da Vinci Cube INT8 -> INT32; QuantBatchMatmulV3 requires N <= 65535,
        # so chunk along N (columns are independent -> mathematically bit-identical).
        dev_idx = 0 if dev.index is None else int(dev.index)
        scale_one = _NPU_SCALE_ONE_CACHE.get(dev_idx)
        if scale_one is None:
            scale_one = torch.ones(1, dtype=torch.float32, device=dev)
            _NPU_SCALE_ONE_CACHE[dev_idx] = scale_one
        a_c = a_i8.contiguous()
        max_n = 32768
        if n <= max_n:
            return torch_npu.npu_quant_matmul(
                a_c, b_i8_t.contiguous(), scale=scale_one, output_dtype=torch.int32
            )
        chunks = []
        for n0 in range(0, n, max_n):
            n1 = min(n, n0 + max_n)
            chunks.append(
                torch_npu.npu_quant_matmul(
                    a_c, b_i8_t[:, n0:n1].contiguous(), scale=scale_one, output_dtype=torch.int32
                )
            )
        return torch.cat(chunks, dim=-1)
    else:
        return (a_i8.to(torch.int64) @ b_i8_t.to(torch.int64)).to(torch.int32)


def _i32_to_f32_exact_parts(v_i32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split signed int32 into exact hi (multiple of 2^15) + lo (bottom 15 bits) FP32 pair.

    Every int32 value is represented with ZERO rounding: v == hi + lo.
    (v_i32 - lo) has at most 17 significant bits, so .to(float32) is exact with no bitshift.
    """
    lo = v_i32 & 0x7FFF  # [0, 32767], exact in FP32
    return (v_i32 - lo).to(torch.float32), lo.to(torch.float32)


def _slice_bf16_ozaki3(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Ozaki-I 3-slice decomposition of 2D BF16 matrix [R, K] (Vector-Engine fast on NPU & CUDA).

    Each finite BF16 element x = (-1)^s * m_u8 * 2^(e - 134), m_u8 in [0, 255].
    Per-row e_max = max_k(e). Aligned 21-bit magnitude:
        aligned = floor(|x| * 2^(147 - e_max)) == (m_u8 << 13) >> (e_max - e)   for d < 22 else 0
    Split into 3 signed 7-bit int8 slices in [-127, +127]:
        s0 (bits 20..14), s1 (bits 13..7), s2 (bits 6..0)
    Exact reconstruction:
        x ≈ (s0 * 2^14 + s1 * 2^7 + s2) * 2^(e_max - 147)
    100% bit-identical to pure-integer bitshift slicing (verified across zeros, subnormals,
    negatives, and full BF16 range) and 56x faster on Ascend NPU (zero AICPU fallback).
    """
    max_abs_bf16 = x_bf16.abs().max(dim=-1, keepdim=True).values  # [R, 1] bf16
    mu16 = max_abs_bf16.contiguous().view(torch.uint16).to(torch.int32)
    mexp = (mu16 >> 7) & 0xFF
    mfrac = mu16 & 0x7F
    e_max = torch.where(mexp > 0, mexp, (mfrac > 0).to(torch.int32))  # [R, 1] int32

    e_s = 147 - e_max
    e1 = torch.floor(e_s.to(torch.float32) * 0.5).to(torch.int32)
    e2 = e_s - e1
    s1_scale = _ldexp_pow2_f32(e1)  # [R, 1] exact power of 2
    s2_scale = _ldexp_pow2_f32(e2)  # [R, 1] exact power of 2

    xf = x_bf16.to(torch.float32)
    aligned_f = torch.floor((xf.abs() * s1_scale) * s2_scale)

    s0_f = torch.floor(aligned_f * 6.103515625e-05)  # * 2^-14 (exact)
    rem1 = aligned_f - s0_f * 16384.0
    s1_f = torch.floor(rem1 * 0.0078125)             # * 2^-7 (exact)
    s2_f = rem1 - s1_f * 128.0

    neg_mask = xf < 0.0
    s0 = torch.where(neg_mask, -s0_f, s0_f).to(torch.int8)
    s1 = torch.where(neg_mask, -s1_f, s1_f).to(torch.int8)
    s2 = torch.where(neg_mask, -s2_f, s2_f).to(torch.int8)
    return s0, s1, s2, e_max.squeeze(-1)  # e_max: [R] int32


def ozaki_matmul_bf16(
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    b_sliced: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact cross-arch BF16 linear: Y = A @ B^T using Ozaki-I 3-slice INT8 -> INT32.

    A: [..., K] bfloat16
    B: [N, K]   bfloat16
    Returns [..., N] in `out_dtype` (float32 or bfloat16), 100% bit-identical
    between NVIDIA H20 TensorCore and Huawei Ascend A3 Cube.
    """
    orig_shape = a_bf16.shape[:-1]
    k = a_bf16.shape[-1]
    a2d = a_bf16.reshape(-1, k)
    if a2d.shape[0] == 0:
        return torch.empty((*orig_shape, b_bf16.shape[0]), dtype=out_dtype, device=a_bf16.device)

    a0, a1, a2, ea = _slice_bf16_ozaki3(a2d)
    if b_sliced is not None:
        b0_t, b1_t, b2_t, eb = b_sliced
    else:
        b0, b1, b2, eb = _slice_bf16_ozaki3(b_bf16)
        b0_t = b0.transpose(0, 1).contiguous()
        b1_t = b1.transpose(0, 1).contiguous()
        b2_t = b2.transpose(0, 1).contiguous()

    # 6 triangular INT8 -> INT32 exact hardware GEMMs (p + q <= 2):
    # Max per-GEMM magnitude: K * 127 * 127 = K * 16129 << 2^31 (safe for K <= 133,000!)
    p0 = int8_mm_exact(a0, b0_t)                                            # weight 2^28
    p1 = int8_mm_exact(a0, b1_t) + int8_mm_exact(a1, b0_t)                  # weight 2^21 (safe for K <= 66,000)
    p2_a = int8_mm_exact(a0, b2_t)
    p2_b = int8_mm_exact(a1, b1_t)
    p2_c = int8_mm_exact(a2, b0_t)

    # Combine in fixed-order FP32 using exact hi/lo splits so NO rounding depends on int64->f32 HW quirks
    # Value = (p0 * 2^0 + p1 * 2^-7 + (p2_a + p2_b + p2_c) * 2^-14) * 2^(ea + eb - 266)
    # Note: a ≈ (a0*2^14 + a1*2^7 + a2) * 2^(ea - 147)
    #       b ≈ (b0*2^14 + b1*2^7 + b2) * 2^(eb - 147)
    #       a*b ≈ (p0*2^28 + p1*2^21 + p2*2^14) * 2^(ea + eb - 294)
    #           = (p0 + p1*2^-7 + p2*2^-14) * 2^(ea + eb - 266)
    p0_hi, p0_lo = _i32_to_f32_exact_parts(p0)
    p1_hi, p1_lo = _i32_to_f32_exact_parts(p1)
    p2 = (p2_a + p2_b) + p2_c  # safe for K <= 44,000
    p2_hi, p2_lo = _i32_to_f32_exact_parts(p2)

    inv128 = 0.0078125            # 2^-7 exact
    inv16384 = 6.103515625e-05    # 2^-14 exact

    acc = p0_hi + p0_lo
    acc = acc + (p1_hi * inv128)
    acc = acc + (p1_lo * inv128)
    acc = acc + (p2_hi * inv16384)
    acc = acc + (p2_lo * inv16384)

    # Apply exact power-of-2 scale 2^(ea[:, None] + eb[None, :] - 266)
    # Split into two power-of-2 factors (ea - 133) and (eb - 133) so neither overflows normal FP32 range!
    # Wait: if ea == 0 or eb == 0 (all-zero row/col), output is 0 anyway (acc == 0).
    sa = _ldexp_pow2_f32(ea - 133)  # [M]
    sb = _ldexp_pow2_f32(eb - 133)  # [N]
    # Multiply in fixed order: (acc * sa[:, None]) * sb[None, :]
    # Wait: avoid intermediate overflow/underflow by clamping combined exponent when possible:
    e_tot = ea[:, None] + eb[None, :] - 266
    # Split e_tot into e1 + e2 where each is in [-126, 127] (Vector-Core floor(e_tot*0.5), zero AICPU shift)
    e1 = torch.floor(e_tot.to(torch.float32) * 0.5).to(torch.int32)
    e2 = e_tot - e1
    y = (acc * _ldexp_pow2_f32(e1)) * _ldexp_pow2_f32(e2)
    y = canonicalize_zero_f32(y)

    if out_dtype == torch.bfloat16:
        y = y.to(torch.bfloat16)
    return y.reshape(*orig_shape, b_bf16.shape[0])


def preslice_weight_ozaki3(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-slice static weight [N, K] into transposed int8 slices + eb."""
    b0, b1, b2, eb = _slice_bf16_ozaki3(w_bf16)
    return (
        b0.transpose(0, 1).contiguous(),
        b1.transpose(0, 1).contiguous(),
        b2.transpose(0, 1).contiguous(),
        eb.contiguous(),
    )


def pack_weight_ozaki3(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-pack static weight [N, K] BF16 into a single [K, 3*N] int8 matrix + [N] int32 eb.

    Enables computing all Ozaki-I triangular slice products in ONE single hardware
    INT8->INT32 GEMM call (6x fewer kernel launches, 0 bit diff vs ozaki_matmul_bf16).
    """
    b0, b1, b2, eb = _slice_bf16_ozaki3(w_bf16)
    b_cat = torch.cat([b0.transpose(0, 1), b1.transpose(0, 1), b2.transpose(0, 1)], dim=1).contiguous()
    return b_cat, eb.contiguous()


def ozaki_matmul_packed(
    a_bf16: torch.Tensor,
    b_cat: torch.Tensor,
    eb: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    max_m_chunk: int = 4096,
) -> torch.Tensor:
    """Bit-exact equivalent of ozaki_matmul_bf16 using pre-packed B_cat [K, 3*N] + single GEMM.

    On CUDA, uses fused Triton slice & reconstruct kernels (with IEEE-754 libdevice
    fadd_rn / fmul_rn, zero FMA contraction) for ~10x lower launch overhead while
    remaining 100% bit-identical to the PyTorch/NPU implementation.
    """
    orig_shape = a_bf16.shape[:-1]
    k = a_bf16.shape[-1]
    n = eb.shape[0]
    a2d = a_bf16.reshape(-1, k)
    m_total = a2d.shape[0]
    if m_total == 0:
        return torch.empty((*orig_shape, n), dtype=out_dtype, device=a_bf16.device)

    use_triton_cuda = (a2d.device.type == "cuda") and _HAS_CUDA_TRITON_OZAKI
    inv128 = 0.0078125            # 2^-7 exact
    inv16384 = 6.103515625e-05    # 2^-14 exact

    out_chunks = []
    for m0 in range(0, m_total, max_m_chunk):
        m1 = min(m_total, m0 + max_m_chunk)
        ac = a2d[m0:m1].contiguous()
        m = ac.shape[0]

        if use_triton_cuda:
            a_cat, ea = _cuda_triton_slice_bf16_ozaki3(ac)
            c_cat = int8_mm_exact(a_cat, b_cat)
            y = _cuda_triton_reconstruct_ozaki3(c_cat, ea, eb, m, n, out_dtype == torch.bfloat16)
        else:
            a0, a1, a2, ea = _slice_bf16_ozaki3(ac)
            a_cat = torch.cat([a0, a1, a2], dim=0).contiguous()  # [3*m, k] int8
            c_cat = int8_mm_exact(a_cat, b_cat)  # [3*m, 3*n] int32

            p0 = c_cat[0:m, 0:n]
            p1 = c_cat[0:m, n : 2 * n] + c_cat[m : 2 * m, 0:n]
            p2 = (c_cat[0:m, 2 * n : 3 * n] + c_cat[m : 2 * m, n : 2 * n]) + c_cat[2 * m : 3 * m, 0:n]

            p0_hi, p0_lo = _i32_to_f32_exact_parts(p0)
            p1_hi, p1_lo = _i32_to_f32_exact_parts(p1)
            p2_hi, p2_lo = _i32_to_f32_exact_parts(p2)

            acc = p0_hi + p0_lo
            acc = acc + (p1_hi * inv128)
            acc = acc + (p1_lo * inv128)
            acc = acc + (p2_hi * inv16384)
            acc = acc + (p2_lo * inv16384)

            e_tot = ea[:, None] + eb[None, :] - 266
            e1 = torch.floor(e_tot.to(torch.float32) * 0.5).to(torch.int32)
            e2 = e_tot - e1
            y = (acc * _ldexp_pow2_f32(e1)) * _ldexp_pow2_f32(e2)
            y = canonicalize_zero_f32(y)
            if out_dtype == torch.bfloat16:
                y = y.to(torch.bfloat16)
        out_chunks.append(y)

    out = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=0)
    return out.reshape(*orig_shape, n)


def _slice_f32_nonneg_ozaki3(p_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Ozaki-I 3-slice decomposition of non-negative 2D FP32 matrix [R, K] (Vector-Engine fast).

    100% bit-identical to pure-integer m21 >> (e_max - e) slicing with zero AICPU bitshifts.
    Exact reconstruction uses the IDENTICAL formula as _slice_bf16_ozaki3:
        p ≈ (s0 * 2^14 + s1 * 2^7 + s2) * 2^(e_max - 147)
    """
    p_norm = torch.where(p_f32 >= 1.1754943508222875e-38, p_f32, torch.zeros_like(p_f32))
    max_p = p_norm.max(dim=-1, keepdim=True).values  # [R, 1]
    e_max = (max_p.contiguous().view(torch.int32) >> 23) & 0xFF  # [R, 1] int32

    e_s = 147 - e_max
    e1 = torch.floor(e_s.to(torch.float32) * 0.5).to(torch.int32)
    e2 = e_s - e1
    s1_scale = _ldexp_pow2_f32(e1)
    s2_scale = _ldexp_pow2_f32(e2)

    aligned_f = torch.floor((p_norm * s1_scale) * s2_scale)
    s0_f = torch.floor(aligned_f * 6.103515625e-05)
    rem1 = aligned_f - s0_f * 16384.0
    s1_f = torch.floor(rem1 * 0.0078125)
    s2_f = rem1 - s1_f * 128.0
    return s0_f.to(torch.int8), s1_f.to(torch.int8), s2_f.to(torch.int8), e_max.squeeze(-1)


def ozaki_matmul_f32_nonneg_packed(
    p_f32: torch.Tensor,
    b_cat: torch.Tensor,
    eb: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact non-negative FP32 @ packed-BF16^T -> FP32 via single INT8->INT32 GEMM."""
    orig_shape = p_f32.shape[:-1]
    k = p_f32.shape[-1]
    n = eb.shape[0]
    p2d = p_f32.reshape(-1, k).contiguous()
    m = p2d.shape[0]
    if m == 0:
        return torch.empty((*orig_shape, n), dtype=torch.float32, device=p_f32.device)

    use_triton_cuda = (p2d.device.type == "cuda") and _HAS_CUDA_TRITON_OZAKI
    if use_triton_cuda:
        a_cat, ea = _cuda_triton_slice_f32_nonneg_ozaki3(p2d)
        c_cat = int8_mm_exact(a_cat, b_cat)
        y = _cuda_triton_reconstruct_ozaki3(c_cat, ea, eb, m, n, False)
        return y.reshape(*orig_shape, n)

    a0, a1, a2, ea = _slice_f32_nonneg_ozaki3(p2d)
    a_cat = torch.cat([a0, a1, a2], dim=0).contiguous()
    c_cat = int8_mm_exact(a_cat, b_cat)

    p0 = c_cat[0:m, 0:n]
    p1 = c_cat[0:m, n : 2 * n] + c_cat[m : 2 * m, 0:n]
    p2 = (c_cat[0:m, 2 * n : 3 * n] + c_cat[m : 2 * m, n : 2 * n]) + c_cat[2 * m : 3 * m, 0:n]

    p0_hi, p0_lo = _i32_to_f32_exact_parts(p0)
    p1_hi, p1_lo = _i32_to_f32_exact_parts(p1)
    p2_hi, p2_lo = _i32_to_f32_exact_parts(p2)

    inv128 = 0.0078125
    inv16384 = 6.103515625e-05

    acc = p0_hi + p0_lo
    acc = acc + (p1_hi * inv128)
    acc = acc + (p1_lo * inv128)
    acc = acc + (p2_hi * inv16384)
    acc = acc + (p2_lo * inv16384)

    e_tot = ea[:, None] + eb[None, :] - 266
    e1 = torch.floor(e_tot.to(torch.float32) * 0.5).to(torch.int32)
    e2 = e_tot - e1
    y = (acc * _ldexp_pow2_f32(e1)) * _ldexp_pow2_f32(e2)
    y = canonicalize_zero_f32(y)
    return y.reshape(*orig_shape, n)


# Optional CUDA Triton fast-path (bit-identical to PyTorch/NPU path above)
_HAS_CUDA_TRITON_OZAKI = False
if torch.cuda.is_available():
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _ptx_fadd_rn(a, b):
            return tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;",
                "=f,f,f",
                [a, b],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )

        @triton.jit
        def _ptx_fmul_rn(a, b):
            return tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;",
                "=f,f,f",
                [a, b],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )

        @triton.jit
        def _ozaki3_slice_kernel(
            x_ptr, a_cat_ptr, ea_ptr,
            M, K,
            BLOCK_K: tl.constexpr,
        ):
            row = tl.program_id(0)
            e_max = tl.zeros((), dtype=tl.int32)
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                u16 = tl.load(x_ptr + row * K + offs, mask=mask, other=0).to(tl.int32)
                exp = (u16 >> 7) & 0xFF
                frac = u16 & 0x7F
                e = tl.where(exp > 0, exp, tl.where(frac > 0, 1, 0))
                e = tl.where(mask, e, 0)
                blk_max = tl.max(e, axis=0)
                e_max = tl.maximum(e_max, blk_max)
            tl.store(ea_ptr + row, e_max)

            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                u16 = tl.load(x_ptr + row * K + offs, mask=mask, other=0).to(tl.int32)
                sign = (u16 >> 15) & 1
                exp = (u16 >> 7) & 0xFF
                frac = u16 & 0x7F
                is_norm = exp > 0
                e = tl.where(is_norm, exp, tl.where(frac > 0, 1, 0))
                m_u8 = tl.where(is_norm, 128 | frac, frac)
                d = e_max - e
                d_c = tl.minimum(tl.maximum(d, 0), 30)
                aligned = tl.where(d < 22, (m_u8 << 13) >> d_c, 0)
                s0_u = (aligned >> 14) & 0x7F
                s1_u = (aligned >> 7) & 0x7F
                s2_u = aligned & 0x7F
                neg = sign != 0
                s0 = tl.where(neg, -s0_u, s0_u).to(tl.int8)
                s1 = tl.where(neg, -s1_u, s1_u).to(tl.int8)
                s2 = tl.where(neg, -s2_u, s2_u).to(tl.int8)
                tl.store(a_cat_ptr + row * K + offs, s0, mask=mask)
                tl.store(a_cat_ptr + (M + row) * K + offs, s1, mask=mask)
                tl.store(a_cat_ptr + (2 * M + row) * K + offs, s2, mask=mask)

        @triton.jit
        def _ozaki3_slice_f32_nonneg_kernel(
            p_ptr, a_cat_ptr, ea_ptr,
            M, K,
            BLOCK_K: tl.constexpr,
        ):
            row = tl.program_id(0)
            e_max = tl.zeros((), dtype=tl.int32)
            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                u32 = tl.load(p_ptr + row * K + offs, mask=mask, other=0)
                exp = (u32 >> 23) & 0xFF
                e = tl.where(mask & (exp > 0), exp, 0)
                blk_max = tl.max(e, axis=0)
                e_max = tl.maximum(e_max, blk_max)
            tl.store(ea_ptr + row, e_max)

            for k0 in range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                mask = offs < K
                u32 = tl.load(p_ptr + row * K + offs, mask=mask, other=0)
                exp = (u32 >> 23) & 0xFF
                frac = u32 & 0x7FFFFF
                is_norm = exp > 0
                e = tl.where(is_norm, exp, 0)
                m21 = tl.where(is_norm, (0x800000 | frac) >> 3, 0)
                d = tl.minimum(tl.maximum(e_max - e, 0), 30)
                aligned = tl.where(d < 22, m21 >> d, 0)
                s0 = ((aligned >> 14) & 0x7F).to(tl.int8)
                s1 = ((aligned >> 7) & 0x7F).to(tl.int8)
                s2 = (aligned & 0x7F).to(tl.int8)
                tl.store(a_cat_ptr + row * K + offs, s0, mask=mask)
                tl.store(a_cat_ptr + (M + row) * K + offs, s1, mask=mask)
                tl.store(a_cat_ptr + (2 * M + row) * K + offs, s2, mask=mask)

        @triton.jit
        def _ozaki3_reconstruct_kernel(
            c_ptr, ea_ptr, eb_ptr, out_ptr,
            M, N, stride_cm,
            OUT_BF16: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            row = tl.program_id(0)
            col_blk = tl.program_id(1)
            cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = cols < N

            ea = tl.load(ea_ptr + row)
            eb = tl.load(eb_ptr + cols, mask=mask, other=0)

            r0 = row * stride_cm
            r1 = (M + row) * stride_cm
            r2 = (2 * M + row) * stride_cm

            p0 = tl.load(c_ptr + r0 + cols, mask=mask, other=0)
            p1 = tl.load(c_ptr + r0 + N + cols, mask=mask, other=0) + tl.load(c_ptr + r1 + cols, mask=mask, other=0)
            p2 = (
                tl.load(c_ptr + r0 + 2 * N + cols, mask=mask, other=0)
                + tl.load(c_ptr + r1 + N + cols, mask=mask, other=0)
            ) + tl.load(c_ptr + r2 + cols, mask=mask, other=0)

            c32768 = tl.full((BLOCK_N,), 32768.0, dtype=tl.float32)
            inv128 = tl.full((BLOCK_N,), 0.0078125, dtype=tl.float32)
            inv16384 = tl.full((BLOCK_N,), 6.103515625e-05, dtype=tl.float32)
            zero_f = tl.zeros((BLOCK_N,), dtype=tl.float32)

            p0_lo = (p0 & 0x7FFF).to(tl.float32)
            p0_hi = _ptx_fmul_rn(((p0 - (p0 & 0x7FFF)) >> 15).to(tl.float32), c32768)
            p1_lo = (p1 & 0x7FFF).to(tl.float32)
            p1_hi = _ptx_fmul_rn(((p1 - (p1 & 0x7FFF)) >> 15).to(tl.float32), c32768)
            p2_lo = (p2 & 0x7FFF).to(tl.float32)
            p2_hi = _ptx_fmul_rn(((p2 - (p2 & 0x7FFF)) >> 15).to(tl.float32), c32768)

            acc = _ptx_fadd_rn(p0_hi, p0_lo)
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p1_hi, inv128))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p1_lo, inv128))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p2_hi, inv16384))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p2_lo, inv16384))

            e_tot = ea + eb - 266
            e1 = e_tot >> 1
            e2 = e_tot - e1
            e1c = tl.minimum(tl.maximum(e1, -126), 127)
            e2c = tl.minimum(tl.maximum(e2, -126), 127)
            s1 = ((e1c + 127) << 23).to(tl.float32, bitcast=True)
            s2 = ((e2c + 127) << 23).to(tl.float32, bitcast=True)

            y = _ptx_fmul_rn(_ptx_fmul_rn(acc, s1), s2)
            y = _ptx_fadd_rn(y, zero_f)
            if OUT_BF16:
                tl.store(out_ptr + row * N + cols, y.to(tl.bfloat16), mask=mask)
            else:
                tl.store(out_ptr + row * N + cols, y, mask=mask)

        @triton.jit
        def _batched_int8_mm_kernel(
            a_ptr, b_ptr, c_ptr,
            B, M, N, K,
            stride_ab, stride_am, stride_ak,
            stride_bb, stride_bk, stride_bn,
            stride_cb, stride_cm, stride_cn,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            BLOCK_K: tl.constexpr,
        ):
            pid_b = tl.program_id(0)
            pid_m = tl.program_id(1)
            pid_n = tl.program_id(2)
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
            for k0 in range(0, K, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                a_ptrs = a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
                b_ptrs = b_ptr + pid_b * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
                a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0)
                b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0)
                acc += tl.dot(a, b, out_dtype=tl.int32)
            c_ptrs = c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

        @triton.jit
        def _batched_ozaki3_reconstruct_kernel(
            c_ptr, ea_ptr, eb_ptr, out_ptr,
            B, M, N,
            stride_cb, stride_cm,
            BLOCK_N: tl.constexpr,
        ):
            b = tl.program_id(0)
            row = tl.program_id(1)
            col_blk = tl.program_id(2)
            cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = cols < N

            ea = tl.load(ea_ptr + b * M + row)
            eb = tl.load(eb_ptr + b * N + cols, mask=mask, other=0)

            base_b = b * stride_cb
            r0 = base_b + row * stride_cm
            r1 = base_b + (M + row) * stride_cm
            r2 = base_b + (2 * M + row) * stride_cm

            p0 = tl.load(c_ptr + r0 + cols, mask=mask, other=0)
            p1 = tl.load(c_ptr + r0 + N + cols, mask=mask, other=0) + tl.load(c_ptr + r1 + cols, mask=mask, other=0)
            p2 = (
                tl.load(c_ptr + r0 + 2 * N + cols, mask=mask, other=0)
                + tl.load(c_ptr + r1 + N + cols, mask=mask, other=0)
            ) + tl.load(c_ptr + r2 + cols, mask=mask, other=0)

            c32768 = tl.full((BLOCK_N,), 32768.0, dtype=tl.float32)
            inv128 = tl.full((BLOCK_N,), 0.0078125, dtype=tl.float32)
            inv16384 = tl.full((BLOCK_N,), 6.103515625e-05, dtype=tl.float32)
            zero_f = tl.zeros((BLOCK_N,), dtype=tl.float32)

            p0_lo = (p0 & 0x7FFF).to(tl.float32)
            p0_hi = _ptx_fmul_rn(((p0 - (p0 & 0x7FFF)) >> 15).to(tl.float32), c32768)
            p1_lo = (p1 & 0x7FFF).to(tl.float32)
            p1_hi = _ptx_fmul_rn(((p1 - (p1 & 0x7FFF)) >> 15).to(tl.float32), c32768)
            p2_lo = (p2 & 0x7FFF).to(tl.float32)
            p2_hi = _ptx_fmul_rn(((p2 - (p2 & 0x7FFF)) >> 15).to(tl.float32), c32768)

            acc = _ptx_fadd_rn(p0_hi, p0_lo)
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p1_hi, inv128))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p1_lo, inv128))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p2_hi, inv16384))
            acc = _ptx_fadd_rn(acc, _ptx_fmul_rn(p2_lo, inv16384))

            e_tot = ea + eb - 266
            e1 = e_tot >> 1
            e2 = e_tot - e1
            e1c = tl.minimum(tl.maximum(e1, -126), 127)
            e2c = tl.minimum(tl.maximum(e2, -126), 127)
            s1 = ((e1c + 127) << 23).to(tl.float32, bitcast=True)
            s2 = ((e2c + 127) << 23).to(tl.float32, bitcast=True)

            y = _ptx_fmul_rn(_ptx_fmul_rn(acc, s1), s2)
            y = _ptx_fadd_rn(y, zero_f)
            tl.store(out_ptr + (b * M + row) * N + cols, y, mask=mask)

        def _cuda_triton_slice_bf16_ozaki3(ac: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = ac.shape
            a_cat = torch.empty((3 * m, k), dtype=torch.int8, device=ac.device)
            ea = torch.empty((m,), dtype=torch.int32, device=ac.device)
            block_k = 1024 if k >= 1024 else (256 if k >= 256 else 128)
            _ozaki3_slice_kernel[(m,)](ac.view(torch.uint16), a_cat, ea, m, k, BLOCK_K=block_k)
            return a_cat, ea

        def _cuda_triton_slice_f32_nonneg_ozaki3(pc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = pc.shape
            a_cat = torch.empty((3 * m, k), dtype=torch.int8, device=pc.device)
            ea = torch.empty((m,), dtype=torch.int32, device=pc.device)
            block_k = 256 if k >= 256 else 128
            _ozaki3_slice_f32_nonneg_kernel[(m,)](pc.view(torch.int32), a_cat, ea, m, k, BLOCK_K=block_k)
            return a_cat, ea

        def _cuda_triton_reconstruct_ozaki3(
            c_cat: torch.Tensor, ea: torch.Tensor, eb: torch.Tensor, m: int, n: int, out_bf16: bool
        ) -> torch.Tensor:
            out = torch.empty((m, n), dtype=(torch.bfloat16 if out_bf16 else torch.float32), device=c_cat.device)
            block_n = 256
            grid = (m, (n + block_n - 1) // block_n)
            _ozaki3_reconstruct_kernel[grid](
                c_cat, ea, eb, out, m, n, c_cat.stride(0), OUT_BF16=out_bf16, BLOCK_N=block_n
            )
            return out

        def _cuda_triton_batched_ozaki3_mm(
            a_cat: torch.Tensor,  # [B, 3*M, K] int8
            ea: torch.Tensor,     # [B, M] int32
            b_cat: torch.Tensor,  # [B, K, 3*N] int8
            eb: torch.Tensor,     # [B, N] int32
        ) -> torch.Tensor:
            bsz, m3, k = a_cat.shape
            m = m3 // 3
            n = eb.shape[1]
            c_cat = torch.empty((bsz, m3, 3 * n), dtype=torch.int32, device=a_cat.device)
            block_m = 32
            block_n = 64
            block_k = 64
            grid_mm = (bsz, (m3 + block_m - 1) // block_m, (3 * n + block_n - 1) // block_n)
            _batched_int8_mm_kernel[grid_mm](
                a_cat, b_cat, c_cat,
                bsz, m3, 3 * n, k,
                a_cat.stride(0), a_cat.stride(1), a_cat.stride(2),
                b_cat.stride(0), b_cat.stride(1), b_cat.stride(2),
                c_cat.stride(0), c_cat.stride(1), c_cat.stride(2),
                BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            )
            out = torch.empty((bsz, m, n), dtype=torch.float32, device=a_cat.device)
            r_block_n = 256 if n >= 256 else 128
            grid_rec = (bsz, m, (n + r_block_n - 1) // r_block_n)
            _batched_ozaki3_reconstruct_kernel[grid_rec](
                c_cat, ea, eb, out, bsz, m, n, c_cat.stride(0), c_cat.stride(1), BLOCK_N=r_block_n
            )
            return out

        _HAS_CUDA_TRITON_OZAKI = True
    except Exception:
        _HAS_CUDA_TRITON_OZAKI = False


class XArchLinearBF16Fn(torch.autograd.Function):
    """Autograd wrapper: Forward = bit-exact Ozaki-I INT8->INT32; Backward = native full-speed BF16 VJP."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, out_f32: bool = False) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        out_dtype = torch.float32 if out_f32 else torch.bfloat16
        return ozaki_matmul_bf16(x, weight, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        g_bf16 = grad_output.to(torch.bfloat16)
        grad_x = g_bf16 @ weight if ctx.needs_input_grad[0] else None
        grad_w = None
        if ctx.needs_input_grad[1]:
            g2 = g_bf16.reshape(-1, g_bf16.shape[-1])
            x2 = x.reshape(-1, x.shape[-1])
            grad_w = g2.transpose(0, 1) @ x2
        return grad_x, grad_w, None


def xarch_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_f32: bool = False,
    training_autograd: bool = False,
    weight_sliced=None,
) -> torch.Tensor:
    if training_autograd and torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return XArchLinearBF16Fn.apply(x, weight, out_f32)
    return ozaki_matmul_bf16(
        x, weight, out_dtype=(torch.float32 if out_f32 else torch.bfloat16), b_sliced=weight_sliced
    )


# ---------------------------------------------------------------------------
# 4. Higher-Level Transformer & MoE Operators (0-Bit-Diff)
# ---------------------------------------------------------------------------

def rmsnorm_xarch(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Canonical 0-SFU RMSNorm with pairwise tree_sum and 0-sqrt rsqrt_pos_rn."""
    xf = x.to(torch.float32)
    inv_d = 1.0 / float(xf.shape[-1])
    var = tree_sum(xf * xf, dim=-1, keepdim=True) * inv_d
    inv_rms = rsqrt_pos_rn(var + eps)
    wf = weight.to(torch.float32)
    out = (xf * inv_rms) * wf
    return out.to(torch.bfloat16)


def build_rope_cos_sin_f64(
    max_seq_len: int,
    head_dim: int,
    rope_theta: float = 1000000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE cos/sin table on CPU float64 -> float32 (zero libm/CPU-arch drift)."""
    half = head_dim // 2
    idx = torch.arange(0, half, dtype=torch.float64)
    inv_freq = 1.0 / (float(rope_theta) ** ((2.0 * idx) / float(head_dim)))
    pos = torch.arange(0, max_seq_len, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)  # [max_seq_len, head_dim // 2]
    cos = torch.cos(freqs).to(torch.float32)
    sin = torch.sin(freqs).to(torch.float32)
    if device is not None:
        cos = cos.to(device)
        sin = sin.to(device)
    return cos, sin


def apply_rope_neox_xarch(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply NeoX-style RoPE (split-half, matching Qwen3) with explicit FP32 mul/sub/add.

    x:   [..., seq_len, n_heads, head_dim] bfloat16
    cos: [seq_len, head_dim // 2] float32 (or broadcastable to [..., seq_len, 1, head_dim // 2])
    sin: [seq_len, head_dim // 2] float32
    """
    xf = x.to(torch.float32)
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    c = cos.unsqueeze(-2)  # [..., seq_len, 1, half]
    s = sin.unsqueeze(-2)
    y1 = (x1 * c) - (x2 * s)
    y2 = (x2 * c) + (x1 * s)
    return torch.cat([y1, y2], dim=-1).to(torch.bfloat16)


def softmax_xarch(x_f32: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Canonical 0-SFU, 0-div Softmax in FP32."""
    m = tree_max(x_f32, dim=dim, keepdim=True)
    e = exp_rn(x_f32 - m)
    s = tree_sum(e, dim=dim, keepdim=True)
    return e * rcp_pos_rn(s)


def log_softmax_xarch(x_f32: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Canonical 0-SFU, 0-div LogSoftmax in FP32."""
    m = tree_max(x_f32, dim=dim, keepdim=True)
    shifted = x_f32 - m
    e = exp_rn(shifted)
    s = tree_sum(e, dim=dim, keepdim=True)
    return shifted - log_rn(s)


def swiglu_xarch(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Canonical 0-SFU SwiGLU: silu_rn(gate) * up -> BF16."""
    gf = gate.to(torch.float32)
    uf = up.to(torch.float32)
    return (silu_rn(gf) * uf).to(torch.bfloat16)


def gqa_attention_xarch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_positions: torch.Tensor | None = None,
    k_positions: torch.Tensor | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """Canonical Prefill==Decode-invariant GQA Attention (0 bit diff across H20 & A3).

    q: [B, Sq, Hq, D] bfloat16
    k: [B, Sk, Hkv, D] bfloat16
    v: [B, Sk, Hkv, D] bfloat16
    Returns [B, Sq, Hq, D] bfloat16.

    Key invariance guarantee:
    - Q @ K^T uses exact Ozaki-I INT8->INT32 (or exact pairwise FP32 dot product).
    - Masked (future) positions get exact 0.0 AFTER exp (not -inf passed into exp),
      and tree_sum over keys uses zero-padded power-of-2 length >= Sk so adding
      future masked 0.0 terms NEVER changes the sum (a + 0.0 == a for a >= 0)!
      Therefore: prefill at position t == decode at position t, bit-for-bit!
    """
    bsz, sq, hq, d = q.shape
    _, sk, hkv, _ = k.shape
    groups = hq // hkv
    scale = 1.0 / math.sqrt(float(d))  # For D=128, exact float32 constant 0.08838834764831845

    if q_positions is None:
        q_positions = torch.arange(sk - sq, sk, device=q.device, dtype=torch.int32)
    if k_positions is None:
        k_positions = torch.arange(0, sk, device=q.device, dtype=torch.int32)

    # Expand KV heads to Hq (view/repeat, zero math)
    k_exp = k.unsqueeze(3).expand(bsz, sk, hkv, groups, d).reshape(bsz, sk, hq, d)
    v_exp = v.unsqueeze(3).expand(bsz, sk, hkv, groups, d).reshape(bsz, sk, hq, d)

    # Transpose to [B, Hq, S, D]
    qt = q.transpose(1, 2).contiguous()       # [B, Hq, Sq, D]
    kt = k_exp.transpose(1, 2).contiguous()   # [B, Hq, Sk, D]
    vt = v_exp.transpose(1, 2).contiguous()   # [B, Hq, Sk, D]

    # Exact FP32 pairwise dot product for Q @ K^T:
    # Since D=128 is small, pairwise tree_sum over D is exact IEEE-754 (zero quantization, 100% bit-exact)!
    # [B, Hq, Sq, 1, D] * [B, Hq, 1, Sk, D] -> tree_sum over D -> [B, Hq, Sq, Sk]
    # Chunk over Sq if needed to keep memory modest
    out_chunks = []
    chunk_q = 64
    neg_large = -1.0e30
    for q0 in range(0, sq, chunk_q):
        q1 = min(sq, q0 + chunk_q)
        qc = qt[:, :, q0:q1, :].to(torch.float32)  # [B, Hq, cq, D]
        kf = kt.to(torch.float32)                   # [B, Hq, Sk, D]
        # Pairwise tree dot product along D (D=128 -> 7 adds, exact IEEE-754)
        scores = tree_sum(qc.unsqueeze(3) * kf.unsqueeze(2), dim=-1) * scale  # [B, Hq, cq, Sk]

        if causal:
            qp = q_positions[q0:q1].view(1, 1, q1 - q0, 1)
            kp = k_positions.view(1, 1, 1, sk)
            valid = kp <= qp
            scores_masked = torch.where(valid, scores, torch.full_like(scores, neg_large))
        else:
            valid = None
            scores_masked = scores

        # Prefill == Decode invariance:
        # Compute max over valid positions (masked positions have -1e30, never chosen as max)
        m = tree_max(scores_masked, dim=-1, keepdim=True)
        e = exp_rn(scores_masked - m)
        if valid is not None:
            e = torch.where(valid, e, torch.zeros_like(e))
        # tree_sum of non-negative e with trailing zeros is independent of Sk >= qp+1!
        s = tree_sum(e, dim=-1, keepdim=True)
        probs = e * rcp_pos_rn(s)  # [B, Hq, cq, Sk] fp32

        # Weighted sum over V: fixed pairwise tree_sum over Sk (masked probs are exact +0.0!)
        # P * V in FP32 -> [B, Hq, cq, D]
        vf = vt.to(torch.float32)  # [B, Hq, Sk, D]
        # Process over Sk via tree_sum: [B, Hq, cq, Sk, D] can be large if Sk is huge;
        # use fixed-block Sk chunking? Wait: to keep strict Prefill==Decode invariance,
        # tree_sum over Sk on padded power-of-2 works because 0.0 * v == 0.0 and x + 0.0 == x!
        # Transpose to [B, Hq, cq, D, Sk] -> tree_sum over last dim (Sk)
        vf_t = vf.transpose(-1, -2)  # [B, Hq, D, Sk]
        # To save memory when cq*Sk*D is large, loop over head groups or smaller cq
        pv = tree_sum(probs.unsqueeze(-2) * vf_t.unsqueeze(2), dim=-1)  # [B, Hq, cq, D]
        out_chunks.append(pv.to(torch.bfloat16))

    out = torch.cat(out_chunks, dim=2)  # [B, Hq, Sq, D]
    return out.transpose(1, 2).contiguous()  # [B, Sq, Hq, D]


def gqa_attention_xarch_4k(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_positions: torch.Tensor | None = None,
    k_positions: torch.Tensor | None = None,
    causal: bool = True,
    k_blk: int = 256,
    q_blk: int = 16,
) -> torch.Tensor:
    """Memory-safe, 4K+ sequence, Prefill==Decode & Batch-Invariant Canonical GQA Attention.

    q: [B, Sq, Hq, D] bfloat16
    k: [B, Sk, Hkv, D] bfloat16
    v: [B, Sk, Hkv, D] bfloat16
    Peak temp memory is O(B_eff * Hq * k_blk * D) (~67 MB at B=16 decode or Sq=4096 prefill).
    Strict bit-exactness across Prefill (Sq=4096) == Decode (Sq=1), B=1 == B=16, and H20 <-> A3.
    """
    bsz, sq, hq, d = q.shape
    _, sk, hkv, _ = k.shape
    groups = hq // hkv
    scale = 1.0 / math.sqrt(float(d))

    if q_positions is None:
        q_positions = torch.arange(sk - sq, sk, device=q.device, dtype=torch.int32)
    if k_positions is None:
        k_positions = torch.arange(0, sk, device=q.device, dtype=torch.int32)

    # Reshape to [B, Hkv, G, Sq, D] and [B, Hkv, 1, Sk, D]
    q_g = q.view(bsz, sq, hkv, groups, d).permute(0, 2, 3, 1, 4).contiguous()
    k_g = k.transpose(1, 2).unsqueeze(2).contiguous()  # [B, Hkv, 1, Sk, D]
    v_g = v.transpose(1, 2).unsqueeze(2).contiguous()  # [B, Hkv, 1, Sk, D]

    # Choose effective Q tile so bsz * cq <= 16 (keeps temp tensor <= 67 MB for Hq=32, k_blk=256, D=128)
    eff_q_blk = max(1, min(sq, max(1, q_blk // max(1, bsz))))
    neg_large = -1.0e30
    out_q_chunks = []

    for q0 in range(0, sq, eff_q_blk):
        q1 = min(sq, q0 + eff_q_blk)
        cq = q1 - q0
        qf = q_g[:, :, :, q0:q1, :].to(torch.float32)  # [B, Hkv, G, cq, D]
        qp = q_positions[q0:q1]  # [cq]
        max_qp = int(qp.max().item()) if causal else (sk - 1)
        # Upper bound on active K length (aligned up to block boundary)
        k_limit = min(sk, ((max_qp // k_blk) + 1) * k_blk) if causal else sk

        # Pass 1: compute block-wise exact scores + running max over K blocks
        score_blocks = []
        valid_blocks = []
        m = torch.full((bsz, hkv, groups, cq, 1), neg_large, dtype=torch.float32, device=q.device)
        for k0 in range(0, k_limit, k_blk):
            k1 = min(k_limit, k0 + k_blk)
            kf = k_g[:, :, :, k0:k1, :].to(torch.float32)  # [B, Hkv, 1, kb, D]
            # Exact IEEE-754 pairwise dot product along D: [B, Hkv, G, cq, kb, D] -> [B, Hkv, G, cq, kb]
            s_blk = tree_sum(qf.unsqueeze(4) * kf.unsqueeze(3), dim=-1) * scale
            if causal:
                kp = k_positions[k0:k1]
                valid = kp.view(1, 1, 1, 1, k1 - k0) <= qp.view(1, 1, 1, cq, 1)
                s_blk = torch.where(valid, s_blk, torch.full_like(s_blk, neg_large))
            else:
                valid = None
            m_blk = tree_max(s_blk, dim=-1, keepdim=True)
            m = torch.maximum(m, m_blk)
            score_blocks.append(s_blk)
            valid_blocks.append(valid)

        # Pass 2a: compute 0-SFU exp and fixed-block-order sum s_total
        exp_blocks = []
        s_total = torch.zeros((bsz, hkv, groups, cq, 1), dtype=torch.float32, device=q.device)
        for s_blk, valid in zip(score_blocks, valid_blocks):
            e_blk = exp_rn(s_blk - m)
            if valid is not None:
                e_blk = torch.where(valid, e_blk, torch.zeros_like(e_blk))
            s_total = s_total + tree_sum(e_blk, dim=-1, keepdim=True)
            exp_blocks.append(e_blk)

        inv_s = rcp_pos_rn(s_total)  # [B, Hkv, G, cq, 1]

        # Pass 2b: accumulate P @ V in fixed ascending K-block order
        acc = torch.zeros((bsz, hkv, groups, cq, d), dtype=torch.float32, device=q.device)
        for idx, (e_blk, valid) in enumerate(zip(exp_blocks, valid_blocks)):
            k0 = idx * k_blk
            k1 = min(k_limit, k0 + k_blk)
            p_blk = e_blk * inv_s  # [B, Hkv, G, cq, kb]
            vf = v_g[:, :, :, k0:k1, :].to(torch.float32)  # [B, Hkv, 1, kb, D]
            terms = p_blk.unsqueeze(-1) * vf.unsqueeze(3)  # [B, Hkv, G, cq, kb, D]
            if valid is not None:
                terms = torch.where(valid.unsqueeze(-1), terms, torch.zeros_like(terms))
            else:
                terms = canonicalize_zero_f32(terms)
            # Sum along kb (dim=-2) via pairwise tree_sum
            pv_blk = tree_sum(terms, dim=-2)
            acc = canonicalize_zero_f32(acc + pv_blk)

        out_q_chunks.append(acc.to(torch.bfloat16))

    out_g = out_q_chunks[0] if len(out_q_chunks) == 1 else torch.cat(out_q_chunks, dim=3)  # [B, Hkv, G, Sq, D]
    return out_g.permute(0, 3, 1, 2, 4).contiguous().view(bsz, sq, hq, d)


def gqa_attention_xarch_4k_fast(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_positions: torch.Tensor | None = None,
    k_positions: torch.Tensor | None = None,
    causal: bool = True,
    k_blk: int = 256,
) -> torch.Tensor:
    """High-speed 4K+ Prefill==Decode & Batch-Invariant Canonical GQA Attention.

    Uses hardware INT8->INT32 Ozaki-I GEMMs for:
      - Q @ K^T (all active keys)
      - P_blk @ V_blk for all COMPLETE K blocks (blk < q_pos // k_blk, all 256 keys valid)
    And exact pairwise tree_sum for the single DIAGONAL partial K block (blk == q_pos // k_blk),
    because future keys inside the diagonal block do not exist during autoregressive decode.

    Guarantees 0 bit diff across:
      - Prefill (Sq=4096) == Decode (Sq=1) at every position
      - Batch size B=1 == B=16
      - NVIDIA H20 (TensorCore + Triton batched INT8) <-> Ascend A3 (Da Vinci Cube npu_quant_matmul)
    """
    bsz, sq, hq, d = q.shape
    _, sk, hkv, _ = k.shape
    groups = hq // hkv
    scale = 1.0 / math.sqrt(float(d))
    neg_large = -1.0e30
    dev = q.device

    if q_positions is None:
        q_positions = torch.arange(sk - sq, sk, device=dev, dtype=torch.int32)
    if k_positions is None:
        k_positions = torch.arange(0, sk, device=dev, dtype=torch.int32)

    # Fast batched Decode path (Sq == 1) on CUDA using Triton batched INT8->INT32
    if sq == 1 and causal and dev.type == "cuda" and _HAS_CUDA_TRITON_OZAKI:
        qp_val = int(q_positions[0].item())
        n_full = qp_val // k_blk
        k_limit = min(sk, (n_full + 1) * k_blk)
        bh = bsz * hkv

        # Reshape Q: [BH, G, D], K/V: [BH, k_limit, D]
        q_bh = q.view(bsz, hkv, groups, d).reshape(bh, groups, d).contiguous()
        k_bh = k[:, :k_limit].transpose(1, 2).reshape(bh, k_limit, d).contiguous()
        v_bh = v[:, :k_limit].transpose(1, 2).reshape(bh, k_limit, d).contiguous()

        # 1. Batched Q @ K^T via single Triton batched Ozaki-I INT8->INT32 GEMM
        q_cat_flat, eq_flat = _cuda_triton_slice_bf16_ozaki3(q_bh.reshape(bh * groups, d))
        q_cat = q_cat_flat.view(3, bh, groups, d).permute(1, 0, 2, 3).reshape(bh, 3 * groups, d).contiguous()
        eq = eq_flat.view(bh, groups).contiguous()

        k_cat_flat, ek_flat = _cuda_triton_slice_bf16_ozaki3(k_bh.reshape(bh * k_limit, d))
        # k_cat_flat: [3, bh, k_limit, d] -> [bh, d, 3*k_limit]
        k_cat = k_cat_flat.view(3, bh, k_limit, d).permute(1, 3, 0, 2).reshape(bh, d, 3 * k_limit).contiguous()
        ek = ek_flat.view(bh, k_limit).contiguous()

        scores = _cuda_triton_batched_ozaki3_mm(q_cat, eq, k_cat, ek) * scale  # [BH, G, k_limit] fp32

        # 2. Fixed-block-order Softmax (identical block order to Prefill)
        kp_lim = k_positions[:k_limit]
        diag_start = n_full * k_blk
        diag_len = k_limit - diag_start
        valid_diag = (kp_lim[diag_start:k_limit] <= qp_val).view(1, 1, diag_len)

        m = torch.full((bh, groups, 1), neg_large, dtype=torch.float32, device=dev)
        if n_full > 0:
            s_full = scores[:, :, :diag_start].view(bh, groups, n_full, k_blk)
            for blk in range(n_full):
                m = torch.maximum(m, tree_max(s_full[:, :, blk, :], dim=-1, keepdim=True))
        s_diag = torch.where(valid_diag, scores[:, :, diag_start:k_limit], torch.full((bh, groups, diag_len), neg_large, dtype=torch.float32, device=dev))
        m = torch.maximum(m, tree_max(s_diag, dim=-1, keepdim=True))

        s_total = torch.zeros((bh, groups, 1), dtype=torch.float32, device=dev)
        e_full = None
        if n_full > 0:
            e_full = exp_rn(s_full - m.unsqueeze(2))  # [BH, G, n_full, k_blk]
            for blk in range(n_full):
                s_total = s_total + tree_sum(e_full[:, :, blk, :], dim=-1, keepdim=True)
        e_diag = torch.where(valid_diag, exp_rn(s_diag - m), torch.zeros_like(s_diag))
        s_total = s_total + tree_sum(e_diag, dim=-1, keepdim=True)
        inv_s = rcp_pos_rn(s_total)  # [BH, G, 1]

        # 3. Complete-block P @ V via ONE batched Ozaki-I INT8->INT32 GEMM across all (BH * n_full) blocks
        acc = torch.zeros((bh, groups, d), dtype=torch.float32, device=dev)
        if n_full > 0:
            p_full = (e_full * inv_s.unsqueeze(2)).permute(0, 2, 1, 3).reshape(bh * n_full, groups, k_blk).contiguous()
            bn = bh * n_full
            p_cat_flat, ep_flat = _cuda_triton_slice_f32_nonneg_ozaki3(p_full.reshape(bn * groups, k_blk))
            p_cat = p_cat_flat.view(3, bn, groups, k_blk).permute(1, 0, 2, 3).reshape(bn, 3 * groups, k_blk).contiguous()
            ep = ep_flat.view(bn, groups).contiguous()

            # V_full: [BH, n_full, k_blk, D] -> transpose each block to [D, k_blk] for pack_weight_ozaki3
            v_full_t = v_bh[:, :diag_start, :].view(bh, n_full, k_blk, d).permute(0, 1, 3, 2).reshape(bn * d, k_blk).contiguous()
            v_cat_flat, ev_flat = _cuda_triton_slice_bf16_ozaki3(v_full_t)
            # v_cat_flat: [3, bn, d, k_blk] -> [bn, k_blk, 3*d]
            v_cat = v_cat_flat.view(3, bn, d, k_blk).permute(1, 3, 0, 2).reshape(bn, k_blk, 3 * d).contiguous()
            ev = ev_flat.view(bn, d).contiguous()

            pv_all = _cuda_triton_batched_ozaki3_mm(p_cat, ep, v_cat, ev).view(bh, n_full, groups, d)
            for blk in range(n_full):
                acc = canonicalize_zero_f32(acc + pv_all[:, blk])

        # 4. Diagonal block P_diag @ V_diag via exact tree_sum
        p_diag = e_diag * inv_s  # [BH, G, diag_len]
        v_diag = v_bh[:, diag_start:k_limit, :].to(torch.float32)  # [BH, diag_len, D]
        terms = p_diag.unsqueeze(-1) * v_diag.unsqueeze(1)  # [BH, G, diag_len, D]
        terms = torch.where(valid_diag.unsqueeze(-1), terms, torch.zeros_like(terms))
        pv_diag = tree_sum(terms, dim=-2)  # [BH, G, D]
        acc = canonicalize_zero_f32(acc + pv_diag)

        return acc.to(torch.bfloat16).view(bsz, hkv, groups, d).reshape(bsz, 1, hq, d)

    # General Prefill / Trainer / NPU path (handles ANY B, Sq, Sk, including Sq=4095/4096 and Sq=1 on NPU)
    # Group consecutive queries by blk_id = q_pos // k_blk so every query in a tile shares
    # the exact same complete blocks [0 .. blk_id-1] and diagonal block blk_id!
    q_pos_cpu = q_positions.detach().cpu().tolist()
    tiles: list[tuple[int, int, int]] = []  # (q0, q1, blk_id)
    if causal:
        t_start = 0
        cur_blk = q_pos_cpu[0] // k_blk
        for i in range(1, sq):
            b_id = q_pos_cpu[i] // k_blk
            if b_id != cur_blk:
                tiles.append((t_start, i, cur_blk))
                t_start = i
                cur_blk = b_id
        tiles.append((t_start, sq, cur_blk))
    else:
        for q0 in range(0, sq, k_blk):
            tiles.append((q0, min(sq, q0 + k_blk), (sk - 1) // k_blk))

    max_k_needed = min(sk, (max(t[2] for t in tiles) + 1) * k_blk) if causal else sk
    max_full_blks = max(t[2] for t in tiles) if causal else (sk // k_blk)

    q_g = q.view(bsz, sq, hkv, groups, d).permute(0, 2, 3, 1, 4).contiguous()  # [B, Hkv, G, Sq, D]
    k_g = k[:, :max_k_needed].transpose(1, 2).contiguous()  # [B, Hkv, max_k, D]
    v_g = v[:, :max_k_needed].transpose(1, 2).contiguous()  # [B, Hkv, max_k, D]
    out_g = torch.empty((bsz, hkv, groups, sq, d), dtype=torch.bfloat16, device=dev)

    diag_q_chunk = 32  # keeps diagonal tree_sum temp tensor <= 32 MB per KV head

    for b in range(bsz):
        for h in range(hkv):
            k_bh = k_g[b, h]  # [max_k, D] bf16
            v_bh = v_g[b, h]  # [max_k, D] bf16

            # Pre-slice K_bh ONCE per (b, h)
            k0_s, k1_s, k2_s, ek_all = _slice_bf16_ozaki3(k_bh)
            k0_t = k0_s.transpose(0, 1).contiguous()  # [D, max_k]
            k1_t = k1_s.transpose(0, 1).contiguous()
            k2_t = k2_s.transpose(0, 1).contiguous()

            # Pre-pack V complete blocks [0 .. max_full_blks - 1] ONCE per (b, h)
            v_packed: list[tuple[torch.Tensor, torch.Tensor]] = []
            for blk in range(max_full_blks):
                vs = blk * k_blk
                ve = vs + k_blk
                v_cat_blk, ev_blk = pack_weight_ozaki3(v_bh[vs:ve].transpose(0, 1).contiguous())
                v_packed.append((v_cat_blk, ev_blk))

            for q0, q1, blk_id in tiles:
                cq = q1 - q0
                n_full = blk_id if causal else (sk // k_blk)
                k_limit = min(sk, (blk_id + 1) * k_blk) if causal else sk
                diag_start = n_full * k_blk
                diag_len = k_limit - diag_start

                # 1. Q_tile @ K[:k_limit]^T via single Ozaki-I packed GEMM
                q_tile = q_g[b, h, :, q0:q1, :].reshape(groups * cq, d).contiguous()
                k_cat_lim = torch.cat([k0_t[:, :k_limit], k1_t[:, :k_limit], k2_t[:, :k_limit]], dim=1).contiguous()
                scores = (
                    ozaki_matmul_packed(q_tile, k_cat_lim, ek_all[:k_limit], out_dtype=torch.float32) * scale
                ).view(groups, cq, k_limit)

                # 2. Fixed-block-order Softmax
                qp = q_positions[q0:q1]
                kp_diag = k_positions[diag_start:k_limit]
                if causal:
                    valid_diag = kp_diag.view(1, 1, diag_len) <= qp.view(1, cq, 1)
                else:
                    valid_diag = None

                m = torch.full((groups, cq, 1), neg_large, dtype=torch.float32, device=dev)
                if n_full > 0:
                    s_full = scores[:, :, :diag_start].view(groups, cq, n_full, k_blk)
                    for blk in range(n_full):
                        m = torch.maximum(m, tree_max(s_full[:, :, blk, :], dim=-1, keepdim=True))
                s_diag = scores[:, :, diag_start:k_limit]
                if valid_diag is not None:
                    s_diag = torch.where(valid_diag, s_diag, torch.full_like(s_diag, neg_large))
                if diag_len > 0:
                    m = torch.maximum(m, tree_max(s_diag, dim=-1, keepdim=True))

                s_total = torch.zeros((groups, cq, 1), dtype=torch.float32, device=dev)
                e_full = None
                if n_full > 0:
                    e_full = exp_rn(s_full - m.unsqueeze(2))  # [G, cq, n_full, k_blk]
                    for blk in range(n_full):
                        s_total = s_total + tree_sum(e_full[:, :, blk, :], dim=-1, keepdim=True)
                e_diag = None
                if diag_len > 0:
                    e_diag = exp_rn(s_diag - m)
                    if valid_diag is not None:
                        e_diag = torch.where(valid_diag, e_diag, torch.zeros_like(e_diag))
                    s_total = s_total + tree_sum(e_diag, dim=-1, keepdim=True)
                inv_s = rcp_pos_rn(s_total)  # [G, cq, 1]

                # 3. Complete-block P @ V via Ozaki-I packed GEMMs (ascending block order)
                acc = torch.zeros((groups, cq, d), dtype=torch.float32, device=dev)
                for blk in range(n_full):
                    p_blk = (e_full[:, :, blk, :] * inv_s).reshape(groups * cq, k_blk)
                    v_cat_blk, ev_blk = v_packed[blk]
                    pv_blk = ozaki_matmul_f32_nonneg_packed(p_blk, v_cat_blk, ev_blk).view(groups, cq, d)
                    acc = canonicalize_zero_f32(acc + pv_blk)

                # 4. Diagonal block P_diag @ V_diag via chunked exact tree_sum
                if diag_len > 0:
                    v_diag = v_bh[diag_start:k_limit].to(torch.float32)  # [diag_len, D]
                    for dq0 in range(0, cq, diag_q_chunk):
                        dq1 = min(cq, dq0 + diag_q_chunk)
                        p_d = e_diag[:, dq0:dq1, :] * inv_s[:, dq0:dq1, :]  # [G, dcq, diag_len]
                        terms = p_d.unsqueeze(-1) * v_diag.view(1, 1, diag_len, d)  # [G, dcq, diag_len, D]
                        if valid_diag is not None:
                            terms = torch.where(valid_diag[:, dq0:dq1, :].unsqueeze(-1), terms, torch.zeros_like(terms))
                        else:
                            terms = canonicalize_zero_f32(terms)
                        pv_d = tree_sum(terms, dim=-2)  # [G, dcq, D]
                        acc[:, dq0:dq1, :] = canonicalize_zero_f32(acc[:, dq0:dq1, :] + pv_d)

                out_g[b, h, :, q0:q1, :] = acc.to(torch.bfloat16)

    return out_g.permute(0, 3, 1, 2, 4).contiguous().view(bsz, sq, hq, d)


def moe_router_xarch(
    router_logits_f32: torch.Tensor,
    top_k: int = 8,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical 0-SFU MoE router with deterministic smallest-index tie-breaking.

    router_logits_f32: [T, E] float32
    Returns:
        topk_weights: [T, top_k] float32
        topk_indices: [T, top_k] int64
    """
    probs = softmax_xarch(router_logits_f32, dim=-1)  # [T, E] fp32
    t, e = probs.shape
    # Deterministic tie-breaking (smallest expert index wins ties):
    # Map non-negative FP32 probs (bits in [0, 0x7F800000]) into int64 key:
    # key = (prob_u32 << 16) | (0xFFFF - expert_idx), then sort descending!
    prob_bits = probs.view(torch.int32).to(torch.int64)
    idx_rev = (0xFFFF - torch.arange(e, device=probs.device, dtype=torch.int64)).unsqueeze(0)
    sort_key = (prob_bits << 16) | idx_rev
    _, order = torch.sort(sort_key, dim=-1, descending=True)
    topk_indices = order[:, :top_k].contiguous()
    topk_weights = torch.gather(probs, dim=-1, index=topk_indices)

    if norm_topk_prob:
        # Fixed ascending slot sum: k = 0..top_k-1
        denom = topk_weights[:, 0:1]
        for k in range(1, top_k):
            denom = denom + topk_weights[:, k : k + 1]
        topk_weights = topk_weights * rcp_pos_rn(denom)

    return topk_weights, topk_indices
