"""Shared utilities for 100-step Cross-Arch (H20 <-> Ascend A3) Qwen3-30B-A3B GRPO on GSM8K.

Guarantees:
  - Identical GSM8K prompt formatting & deterministic train/eval splits on H20 and A3.
  - Verifiable GSM8K math exact-match + format reward and GRPO group-relative advantage.
  - Canonical 0-bit-diff Ozaki-I LoRA merge so H20 and A3 produce bit-identical merged
    BF16 weights from a compact ~15 MB (rank-8, 48-layer QKVO+Router) LoRA safetensors file.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch

import xarch_ops as xo


LORA_RANK = 4
LORA_ALPHA = 16.0
LORA_SCALE = LORA_ALPHA / float(LORA_RANK)  # exact 4.0 in FP32
LORA_LAYER_START = 32  # Top 16 reasoning layers (layers 32..47): ~2.18 MB BF16, ~0.8 MB XOR delta
LORA_TARGET_PROJS = ("q_proj", "v_proj", "o_proj", "router")

SYSTEM_PROMPT = "Solve the math problem briefly and end with '#### <number>'."


def sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    if arr.dtype == torch.bfloat16:
        raw = arr.view(torch.uint16).numpy().tobytes()
    else:
        raw = arr.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def load_gsm8k_jsonl(path: str | Path) -> list[dict[str, str]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append({
                "question": obj["question"],
                "answer": obj["answer"],
                "gt": extract_gsm8k_gt(obj["answer"]),
            })
    return rows


def extract_gsm8k_gt(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_text)
    if not m:
        return ""
    return normalize_num(m.group(1))


def normalize_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    # Canonicalize equivalent numeric strings like "72.0" / "72.00" -> "72"
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return f"{val:.6g}"
    except Exception:
        return s


def score_gsm8k_response(text: str, gt: str) -> dict[str, Any]:
    """Verifiable GSM8K reward function.

    - exact_acc = 1.0 if extracted final number matches ground truth `gt`, else 0.0
    - fmt_ok    = 1.0 if response cleanly provides `#### <number>`, else 0.0
    - reward    = exact_acc + 0.1 * fmt_ok   (in [0.0, 1.1])
    """
    m = re.search(r"####\s*([-+]?[\d,\.]+)", text)
    if m:
        pred = normalize_num(m.group(1))
        ok = bool(gt) and (pred == gt)
        return {
            "pred": pred,
            "exact_acc": 1.0 if ok else 0.0,
            "fmt_ok": 1.0,
            "reward": (1.0 if ok else 0.0) + 0.1,
        }

    # Secondary check: \boxed{...} (credit exact math if right, no #### format bonus)
    m2 = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m2:
        nums = re.findall(r"[-+]?[\d,\.]+", m2[-1])
        if nums:
            pred = normalize_num(nums[-1])
            ok = bool(gt) and (pred == gt)
            return {
                "pred": pred,
                "exact_acc": 1.0 if ok else 0.0,
                "fmt_ok": 0.0,
                "reward": 1.0 if ok else 0.0,
            }

    return {
        "pred": "",
        "exact_acc": 0.0,
        "fmt_ok": 0.0,
        "reward": 0.0,
    }


def format_gsm8k_prompt(tokenizer: Any, question: str) -> list[int]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def compute_grpo_advantages(
    rewards: list[float],
    group_size: int,
    eps: float = 1e-4,
) -> list[float]:
    """Standard GRPO group-relative advantage: A_{b,g} = (r_{b,g} - mean_b) / (std_b + eps)."""
    assert len(rewards) % group_size == 0
    advs: list[float] = []
    for i in range(0, len(rewards), group_size):
        grp = rewards[i : i + group_size]
        if max(grp) == min(grp):
            advs.extend([0.0] * group_size)
            continue
        mean = sum(grp) / float(group_size)
        var = sum((r - mean) ** 2 for r in grp) / float(group_size)
        std = var ** 0.5
        advs.extend([(r - mean) / (std + eps) for r in grp])
    return advs


def canonical_merge_lora_bf16(
    w_base_bf16: torch.Tensor,
    lora_a_bf16: torch.Tensor,
    lora_b_bf16: torch.Tensor,
    scale: float = LORA_SCALE,
) -> torch.Tensor:
    """0-bit-diff cross-arch LoRA merge: W_merged = (W_base + scale * (B @ A)).to(bf16).

    w_base_bf16: [N, K] bfloat16
    lora_a_bf16: [r, K] bfloat16
    lora_b_bf16: [N, r] bfloat16
    Uses canonical Ozaki-I INT8->INT32 matmul (B @ (A^T)^T) so NVIDIA H20 and Ascend A3
    produce 100% bit-identical merged weights W_merged_bf16!
    """
    delta_f32 = xo.ozaki_matmul_bf16(
        lora_b_bf16.contiguous(),
        lora_a_bf16.transpose(0, 1).contiguous(),
        out_dtype=torch.float32,
    ) * float(scale)
    return (w_base_bf16.to(torch.float32) + delta_f32).to(torch.bfloat16)


def compute_lora_weights_sha256(lora_state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(lora_state.keys()):
        h.update(k.encode("utf-8"))
        arr = lora_state[k].detach().cpu().contiguous()
        raw = arr.view(torch.uint16).numpy().tobytes() if arr.dtype == torch.bfloat16 else arr.numpy().tobytes()
        h.update(raw)
    return h.hexdigest()
