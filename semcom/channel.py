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
