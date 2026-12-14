"""Non-learned baselines (task B2) and the channel-knowledge helper (B3)."""
import numpy as np
import pytest
import torch

from semcom.baselines import (DCTAnalogMethod, DigitalBoundMethod, capacity_bits, dct_matrix, low_frequency_order,
                              predict_with_csi)
from semcom.models import Classifier


def test_dct_is_orthonormal_and_invertible():
    d = dct_matrix()
    assert torch.allclose(d @ d.T, torch.eye(32), atol=1e-5)
    x = torch.rand(2, 3, 32, 32)
    assert torch.allclose(d.T @ (d @ x @ d.T) @ d, x, atol=1e-5)


def test_low_frequency_order_starts_with_dc_terms():
    o = low_frequency_order()
    assert sorted(o[:3].tolist()) == [0, 1024, 2048] and len(set(o.tolist())) == 3072


@pytest.fixture
def clf():
    torch.manual_seed(0)
    return Classifier(8).eval()


def test_dct_analog_sends_k_symbols_and_is_exact_without_noise(clf):
    x8 = (torch.rand(64, 3, 32, 32) * 255).byte()
    m = DCTAnalogMethod(3072, clf, "cpu").fit(x8)
    x = x8[:4].float() / 255
    s = m.coefficients(x)
    a = s.pow(2).mean(1, keepdim=True).sqrt()
    assert torch.allclose((s / a).pow(2).mean(1), torch.ones(4), atol=1e-4)      # unit power per image
    logits, n = m.predict_csi(x, 200.0, 200.0)                                     # essentially noiseless
    assert np.all(n == 3072)
    assert torch.allclose(logits, clf(x), atol=1e-3)


def test_capacity():
    assert capacity_bits(0.0) == pytest.approx(0.5)
    assert capacity_bits(10 * np.log10(3)) == pytest.approx(1.0)


def test_digital_bound_respects_capacity_and_counts_outages(clf):
    x = torch.rand(3, 3, 32, 32)
    tiny = DigitalBoundMethod(4, clf, "cpu")
    tiny.predict(x, 0.0)                     # 4 uses * 0.5 bit: no JPEG file fits
    assert tiny.outages == 3
    big = DigitalBoundMethod(100_000, clf, "cpu")
    logits, _ = big.predict(x, 20.0)
    bits, cand = big._candidates((x[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy())
    assert torch.allclose(logits[0], cand[int(np.argmax(bits))])     # everything fits: the largest file is chosen
    assert big.outages == 0 and big.failures == 0


def test_digital_bound_fails_when_told_snr_is_too_high(clf):
    x = torch.rand(2, 3, 32, 32)
    m = DigitalBoundMethod(3000, clf, "cpu")
    m.predict_csi(x, snr_true=-5.0, snr_told=20.0)         # rate chosen for 20 dB, channel is at -5 dB
    assert m.failures == 2


def test_predict_with_csi_proposed_matches_predict_when_told_true():
    from semcom.methods import ProposedMethod
    from semcom.models import ProposedSystem
    torch.manual_seed(1)
    m = ProposedMethod(16, ProposedSystem(16), "cpu")
    x = torch.rand(5, 3, 32, 32)
    torch.manual_seed(7)
    a, _ = m.predict(x, 5.0)
    torch.manual_seed(7)
    b, _ = predict_with_csi(m, x, 5.0, 5.0)
    assert torch.allclose(a, b)
