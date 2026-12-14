"""Differentiable AWGN channel with power normalisation.

Convention used everywhere in this project
------------------------------------------
* The channel is REAL-valued: one "symbol" = one real channel use.  (Two real uses = one complex
  symbol, so this is equivalent to a complex channel with the bandwidth ratio counted in real dims.)
* Every transmitted symbol vector is scaled so its average power per symbol is exactly 1.
* SNR = signal power / noise variance = 1 / sigma^2   (per channel use).
  So sigma^2 = 10^(-SNR_dB/10).  BPSK with symbols +-1 has the same SNR definition, which makes the
  conventional (BPSK) pipeline and the learned pipelines directly comparable at equal SNR.
"""
import torch
import torch.nn as nn


def normalize_power(z, eps=1e-8):
    """Scale each row of z (B,k) so mean(z^2) over the k symbols equals 1 (average power constraint).

    This is differentiable, so the encoder can be trained through it.
    """
    power = z.pow(2).mean(dim=1, keepdim=True)
    return z / torch.sqrt(power + eps)


class AWGNChannel(nn.Module):
    """y = x + n,  n ~ N(0, sigma^2 I),  after power-normalising x.

    snr_db may be a python float, a 0-d tensor, or a tensor of shape (B,) / (B,1) giving one SNR per sample.
    Gradients flow to x (reparameterised noise: the noise does not depend on x).
    """

    def forward(self, z, snr_db):
        x = normalize_power(z)
        snr_db = torch.as_tensor(snr_db, dtype=x.dtype, device=x.device)
        if snr_db.dim() > 0:
            snr_db = snr_db.reshape(-1, 1)             # (B,1) so it broadcasts over the k symbols
        sigma = torch.sqrt(10.0 ** (-snr_db / 10.0))
        return x + sigma * torch.randn_like(x)


# ====================================================================== Rayleigh block fading (task B3)
# One fade per image (block fading over the image's k symbols).  The complex gain h has E|h|^2 = 1, so the power gain
# fade^2 = |h|^2 ~ Exp(1) and the instantaneous SNR is   g_inst = g_avg + 10*log10(fade^2)   in dB.
# The SNR a figure is labelled with is always the AVERAGE SNR.  With perfect channel knowledge (CSI) the receiver is
# told g_inst; with average-only CSI it is told g_avg.  Deep fades are floored at FADE_FLOOR_DB so the SNR fed to a
# network stays finite (fade^2 below 1e-4 at -30 dB relative happens with probability about 1e-3).
FADINGS = ("none", "rayleigh")
FADE_FLOOR_DB = -30.0


def fade_db(n, fading="none", generator=None, device="cpu"):
    """Power gain of the fade in dB, one value per image: 0 for "none", 10*log10(Exp(1)) for "rayleigh"."""
    if fading not in FADINGS:
        raise ValueError(f"fading must be one of {FADINGS}, got {fading!r}")
    if fading == "none":
        return torch.zeros(n, device=device)
    power = torch.empty(n).exponential_(1.0, generator=generator)      # |h|^2 ~ Exp(1), mean 1
    return (10.0 * torch.log10(power)).to(device)


def instantaneous_snr_db(avg_snr_db, n, fading="none", generator=None, device="cpu", floor_db=FADE_FLOOR_DB):
    """Instantaneous SNR (dB) of n images whose average SNR is avg_snr_db (a float, or a tensor of shape (n,))."""
    avg = torch.as_tensor(avg_snr_db, dtype=torch.float32, device=device).expand(n)
    inst = avg + fade_db(n, fading, generator, device)
    return inst if fading == "none" else torch.clamp(inst, min=avg - (-floor_db))


def sample_snr_db(n, lo, hi, fading="none", device="cpu", generator=None):
    """Training/validation sampler: average SNR ~ Uniform(lo, hi) per image, then the fade.

    Returns (average SNR, instantaneous SNR), each a (n,) tensor in dB.  With fading="none" both are the same.
    The interface the training scripts call: pass the instantaneous SNR to the channel and to a receiver with
    perfect CSI.
    """
    avg = lo + (hi - lo) * torch.rand(n, generator=generator).to(device)
    return avg, instantaneous_snr_db(avg, n, fading, generator, device)
