"""Rayleigh block-fading sampler (task B3) and per-image SNR in the JPEG pipeline."""
import numpy as np
import pytest
import torch

from semcom.channel import AWGNChannel, FADE_FLOOR_DB, fade_db, instantaneous_snr_db, sample_snr_db
from semcom.jpeg_pipeline import bpsk_demodulate, bpsk_modulate


def test_no_fading_is_zero_db():
    assert torch.all(fade_db(100, "none") == 0)
    a, i = sample_snr_db(50, -5, 20, "none")
    assert torch.equal(a, i) and a.min() >= -5 and a.max() <= 20


def test_rayleigh_power_gain_has_mean_one_and_exponential_shape():
    g = torch.Generator().manual_seed(1)
    p = 10 ** (fade_db(200_000, "rayleigh", g) / 10)
    assert p.mean().item() == pytest.approx(1.0, abs=0.01)
    # Exp(1): P(power > t) = exp(-t)
    for t in (0.1, 0.5, 1.0, 2.0, 4.0):
        assert (p > t).float().mean().item() == pytest.approx(np.exp(-t), abs=0.005)


def test_instantaneous_snr_is_average_plus_fade_and_floored():
    g = torch.Generator().manual_seed(2)
    s = instantaneous_snr_db(10.0, 100_000, "rayleigh", g)
    assert s.min().item() >= 10.0 + FADE_FLOOR_DB - 1e-5
    assert (s < 10.0).float().mean().item() == pytest.approx(1 - np.exp(-1), abs=0.01)   # P(power < 1)


def test_unknown_fading_raises():
    with pytest.raises(ValueError):
        fade_db(3, "rician")


def test_measured_snr_matches_instantaneous_snr():
    torch.manual_seed(3)
    snr = torch.tensor([-3.0, 4.0, 15.0])
    x = torch.randn(3, 20_000)
    y = AWGNChannel()(x, snr)
    noise = y - x / x.pow(2).mean(1, keepdim=True).sqrt()
    measured = 10 * torch.log10(1.0 / noise.pow(2).mean(1))
    assert torch.allclose(measured, snr, atol=0.1)


def test_bpsk_ber_over_rayleigh_matches_closed_form():
    """Uncoded BPSK, one fade per block.  In this project SNR = 1 / sigma^2 per REAL channel use, so over AWGN
    BER = Q(sqrt(SNR)) (see test_jpeg_pipeline), i.e. Eb/N0 = SNR / 2.  Averaging over Rayleigh fading gives
    BER = 0.5 * (1 - sqrt(c / (1 + c))) with c = g / 2 and g the average SNR (linear).
    Uses the same per-bit noise rule as JPEGHammingPipeline.transmit."""
    torch.manual_seed(4)
    gen = torch.Generator().manual_seed(4)
    blocks, n_bits, avg_db = 40_000, 64, 6.0
    inst = instantaneous_snr_db(avg_db, blocks, "rayleigh", gen)
    bits = np.random.default_rng(4).integers(0, 2, blocks * n_bits).astype(np.uint8)
    per_bit = torch.repeat_interleave(inst, n_bits)
    y = torch.from_numpy(bpsk_modulate(bits)) + torch.sqrt(10.0 ** (-per_bit / 10.0)) * torch.randn(len(bits))
    ber = (bpsk_demodulate(y.numpy()) != bits).mean()
    c = 10 ** (avg_db / 10) / 2
    assert ber == pytest.approx(0.5 * (1 - np.sqrt(c / (1 + c))), rel=0.05)
