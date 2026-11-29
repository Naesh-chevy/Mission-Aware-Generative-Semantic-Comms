"""Check that the AWGN layer really produces the SNR it is asked for, has unit power, and is differentiable."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semcom.channel import AWGNChannel, normalize_power  # noqa: E402


def measured_snr_db(z, snr_db):
    """Send z through the channel, then measure signal power / noise power from the actual samples."""
    ch = AWGNChannel()
    x = normalize_power(z)
    y = ch(z, snr_db)
    noise = y - x
    return 10 * torch.log10(x.pow(2).mean() / noise.pow(2).mean()).item()


def test_unit_power():
    z = torch.randn(64, 100) * 7.3 + 2.0          # arbitrary scale and offset
    x = normalize_power(z)
    assert torch.allclose(x.pow(2).mean(dim=1), torch.ones(64), atol=1e-4)


def test_measured_snr_matches_requested():
    torch.manual_seed(0)
    z = torch.randn(2000, 128)                     # 256k noise samples -> SNR estimate error ~0.01 dB
    for snr in [-5.0, 0.0, 5.0, 10.0, 20.0]:
        m = measured_snr_db(z, snr)
        print(f"requested {snr:6.1f} dB   measured {m:7.3f} dB")
        assert abs(m - snr) < 0.1, (snr, m)


def test_per_sample_snr():
    """A (B,) tensor of SNRs gives each row its own noise level."""
    torch.manual_seed(1)
    z = torch.randn(2, 200000)
    ch = AWGNChannel()
    snrs = torch.tensor([0.0, 20.0])
    y = ch(z, snrs)
    x = normalize_power(z)
    for i in range(2):
        m = 10 * torch.log10(x[i].pow(2).mean() / (y[i] - x[i]).pow(2).mean()).item()
        assert abs(m - snrs[i].item()) < 0.1


def test_differentiable():
    z = torch.randn(8, 32, requires_grad=True)
    y = AWGNChannel()(z, 10.0)
    y.pow(2).sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
