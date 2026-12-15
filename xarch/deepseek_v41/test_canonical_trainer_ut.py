"""CPU unit tests for Scheme-1 canonical ops and Canonical-Forward / Native-BF16-Backward autograd."""

from __future__ import annotations

import struct
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import dsv41_xarch_ops as xo
from dsv41_xarch_model import XArchLayer
from dsv41_950_trainer import (
    _CanonicalHeadLogprobAutograd,
    _CanonicalLayerAutograd,
    _sync_live_lora_to_layer,
)


def _u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


class TestCanonicalTrainerAutograd(unittest.TestCase):
    def test_canonical_head_logprob_exact_forward_and_backward(self) -> None:
        torch.manual_seed(7)
        t_len, hc_mult, dim, vocab = 6, 4, 64, 96
        h = torch.randn((1, t_len, hc_mult, dim), dtype=torch.bfloat16, requires_grad=True)
        pre_mix = torch.softmax(torch.randn((1, t_len, hc_mult), dtype=torch.float32), dim=-1)
        pre_mix.requires_grad_(True)
        final_norm_w = torch.ones((dim,), dtype=torch.bfloat16)
        head_w = (torch.randn((vocab, dim), dtype=torch.float32) * 0.05).to(torch.bfloat16)
        head_packed = xo.ozaki_pack_weight_chunked(head_w, max_n_chunk=32)

        model_stub = SimpleNamespace(
            final_norm_weight=final_norm_w,
            norm_eps=1e-20,
            head_weight=head_w,
            head_packed=head_packed,
        )
        gen_pos = torch.tensor([1, 2, 4, 5], dtype=torch.int64)
        targets = torch.tensor([3, 17, 42, 88], dtype=torch.int64)

        # 1. Exact bitwise parity against canonical inference path
        with torch.no_grad():
            hf_ref = XArchLayer._hc_pre(h, pre_mix)
            hn_ref = xo.rmsnorm_xarch(hf_ref, final_norm_w, 1e-20)
            logits_ref = xo.ozaki_matmul_packed(hn_ref[0].index_select(0, gen_pos), head_packed, out_dtype=torch.float32)
            lps_ref = xo.log_softmax_xarch(logits_ref).gather(1, targets.unsqueeze(-1)).squeeze(-1)

        chosen_lp = _CanonicalHeadLogprobAutograd.apply(h, pre_mix, model_stub, gen_pos, targets)
        for a, b in zip(chosen_lp.detach().tolist(), lps_ref.tolist()):
            self.assertEqual(_u32(a), _u32(b))

        # 2. Backward gradients match PyTorch native autograd (cos_sim > 0.999)
        weights = torch.tensor([1.0, -0.5, 0.75, -1.25], dtype=torch.float32)
        loss = -(chosen_lp * weights).sum()
        loss.backward()
        gh_custom = h.grad.detach().float().clone()
        gpm_custom = pre_mix.grad.detach().float().clone()

        h2 = h.detach().clone().requires_grad_(True)
        pm2 = pre_mix.detach().clone().requires_grad_(True)
        h_final_2 = (pm2.unsqueeze(-1) * h2.float()).sum(dim=2).to(torch.bfloat16)
        xf = h_final_2.float()
        h_norm_2 = (final_norm_w.float() * xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-20)).to(
            torch.bfloat16
        )
        logits_2 = F.linear(h_norm_2[0].index_select(0, gen_pos), head_w).float()
        chosen_2 = F.log_softmax(logits_2, dim=-1).gather(1, targets.unsqueeze(-1)).squeeze(-1)
        (-(chosen_2 * weights).sum()).backward()

        cos_h = F.cosine_similarity(gh_custom.flatten(), h2.grad.float().flatten(), dim=0).item()
        cos_pm = F.cosine_similarity(gpm_custom.flatten(), pm2.grad.float().flatten(), dim=0).item()
        self.assertGreater(cos_h, 0.999)
        self.assertGreater(cos_pm, 0.999)
        self.assertTrue(torch.isfinite(gh_custom).all())
        self.assertTrue(torch.isfinite(gpm_custom).all())

    def test_canonical_layer_autograd_exact_forward_and_nonzero_lora_grads(self) -> None:
        torch.manual_seed(13)
        t_len, hc_mult, dim, rank = 5, 4, 16, 2
        h = torch.randn((1, t_len, hc_mult, dim), dtype=torch.bfloat16, requires_grad=True)
        pm = torch.softmax(torch.randn((1, t_len, hc_mult), dtype=torch.float32), dim=-1)
        pm.requires_grad_(True)

        lora_8 = tuple(
            torch.nn.Parameter(torch.randn((rank, dim), dtype=torch.float32) * 0.1)
            if i % 2 == 0
            else torch.nn.Parameter(torch.randn((dim, rank), dtype=torch.float32) * 0.1)
            for i in range(8)
        )

        class _MockLayer:
            device = torch.device("cpu")
            lora: dict = {}

            def forward_batch(self, h_in, pm_in, all_pos, spans, req_l_states, req_shareds, engram_emb_bf16=None):
                a0, b0 = self.lora["wq_a"]
                x0 = h_in[:, :, 0, :]
                delta = xo.ozaki_matmul_bf16(xo.ozaki_matmul_bf16(x0, a0, torch.bfloat16), b0, torch.float32)
                out_h = (h_in.float() + delta.unsqueeze(2) * 0.1).to(torch.bfloat16)
                out_pm = (pm_in * 0.5 + 0.125).to(torch.float32)
                req_shareds[0]["touched"] = True
                return out_h, out_pm

        class _MockTrainer:
            def _forward_layer_diff_with_lora(self, layer, h_r, pm_r, shared_r, lora_r):
                a0, b0 = lora_r[0].to(torch.bfloat16), lora_r[1].to(torch.bfloat16)
                x0 = h_r[:, :, 0, :]
                delta = F.linear(F.linear(x0, a0), b0).float()
                out_h = (h_r.float() + delta.unsqueeze(2) * 0.1).to(torch.bfloat16)
                out_pm = (pm_r * 0.5 + 0.125).to(torch.float32)
                return out_h, out_pm

        layer = _MockLayer()
        trainer = _MockTrainer()
        spans = [(0, 2, 0), (2, 5, 0)]
        all_pos = torch.tensor([0, 1, 0, 1, 2], dtype=torch.int64)
        req_shareds = [{"tag": 0}, {"tag": 1}]
        box = [None]

        # Canonical reference output
        _sync_live_lora_to_layer(layer, lora_8)
        with torch.no_grad():
            h_ref, pm_ref = layer.forward_batch(h, pm, all_pos, spans, [{}, {}], [dict(s) for s in req_shareds])

        h_out, pm_out = _CanonicalLayerAutograd.apply(
            h, pm, *lora_8, trainer, layer, all_pos, spans, req_shareds, box
        )
        self.assertTrue(box[0][0]["touched"])
        self.assertEqual(
            h_out.detach().view(torch.uint8).numpy().tobytes(),
            h_ref.detach().view(torch.uint8).numpy().tobytes(),
        )
        self.assertEqual(
            pm_out.detach().view(torch.uint8).numpy().tobytes(),
            pm_ref.detach().view(torch.uint8).numpy().tobytes(),
        )

        loss = (h_out.float().square().mean() + pm_out.square().mean())
        loss.backward()
        self.assertIsNotNone(h.grad)
        self.assertIsNotNone(pm.grad)
        self.assertGreater(lora_8[0].grad.abs().sum().item(), 0.0)
        self.assertGreater(lora_8[1].grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
