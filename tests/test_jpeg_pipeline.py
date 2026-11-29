"""Checks for the conventional pipeline: Hamming code, BPSK over the AWGN layer, JPEG header stripping."""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semcom.channel import AWGNChannel  # noqa: E402
from semcom.jpeg_pipeline import (JPEGHammingPipeline, bpsk_demodulate, bpsk_modulate, hamming74_decode,  # noqa: E402
                                  hamming74_encode, jpeg_decode, jpeg_encode, split_jpeg)


def test_hamming_roundtrip_no_errors():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 4000).astype(np.uint8)
    assert np.array_equal(hamming74_decode(hamming74_encode(bits)), bits)


def test_hamming_corrects_every_single_error_position():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 400).astype(np.uint8)
    for pos in range(7):
        cw = hamming74_encode(bits).reshape(-1, 7)
        cw[:, pos] ^= 1                                  # one flipped bit in every block
        assert np.array_equal(hamming74_decode(cw.reshape(-1)), bits), pos


def test_hamming_two_errors_not_corrected():
    """Sanity: Hamming(7,4) cannot fix 2 errors in a block (it must NOT silently look perfect)."""
    bits = np.array([1, 0, 1, 1] * 50, dtype=np.uint8)
    cw = hamming74_encode(bits).reshape(-1, 7)
    cw[:, 0] ^= 1
    cw[:, 1] ^= 1
    assert not np.array_equal(hamming74_decode(cw.reshape(-1)), bits)


def test_uncoded_bpsk_ber_matches_theory():
    """BER of BPSK over our channel should be Q(sqrt(SNR)) with SNR = 1/sigma^2."""
    torch.manual_seed(0)
    n = 2_000_000
    bits = np.random.default_rng(2).integers(0, 2, n).astype(np.uint8)
    ch = AWGNChannel()
    for snr_db in [0.0, 4.0, 8.0]:
        y = ch(torch.from_numpy(bpsk_modulate(bits))[None], snr_db)[0].numpy()
        ber = float(np.mean(bpsk_demodulate(y) != bits))
        theory = 0.5 * math.erfc(math.sqrt(10 ** (snr_db / 10)) / math.sqrt(2))   # Q(sqrt(snr))
        print(f"snr {snr_db} dB  BER measured {ber:.5f}  theory {theory:.5f}")
        assert abs(ber - theory) < 0.05 * theory + 2e-4


def _fake_images(n=8):
    rng = np.random.default_rng(3)
    base = rng.integers(0, 256, (n, 1, 1, 3))
    smooth = np.clip(base + rng.integers(-20, 20, (n, 32, 32, 3)), 0, 255).astype(np.uint8)
    return smooth


def test_header_stripping_is_lossless():
    for q in [10, 50, 90]:
        im = _fake_images(1)[0]
        header, payload = jpeg_encode(im, q)
        # decoding header+payload must equal decoding the original JPEG file
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=q)
        ref = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        assert np.array_equal(jpeg_decode(header, payload), ref)
        h2, _ = split_jpeg(buf.getvalue())
        assert h2 == header


class _Stub(nn.Module):
    def forward(self, x):
        return x.mean(dim=(2, 3))[:, :1].repeat(1, 10)


def test_pipeline_error_free_at_high_snr():
    """At 40 dB there are no bit errors: the received image must equal a plain JPEG round trip."""
    torch.manual_seed(0)
    imgs = _fake_images(8)
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255
    pipe = JPEGHammingPipeline(50, _Stub(), "cpu")
    out, n_sym = pipe.transmit(x, 40.0)
    for i in range(len(imgs)):
        h, p = jpeg_encode(imgs[i], 50)
        ref = torch.from_numpy(jpeg_decode(h, p)).permute(2, 0, 1).float() / 255
        assert torch.equal(out[i], ref)
    assert pipe.decode_failures == 0
    # symbols = 7/4 * (payload bits padded to a multiple of 4)
    expect = [(8 * len(jpeg_encode(im, 50)[1]) + 3) // 4 * 7 for im in imgs]
    assert np.array_equal(n_sym, np.array(expect))


def test_pipeline_breaks_at_very_low_snr():
    """At -5 dB the raw BER is ~21%: decoding must degrade (otherwise the channel is not being applied)."""
    torch.manual_seed(0)
    imgs = _fake_images(16)
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255
    pipe = JPEGHammingPipeline(50, _Stub(), "cpu")
    out, _ = pipe.transmit(x, -5.0)
    clean = JPEGHammingPipeline(50, _Stub(), "cpu").transmit(x, 40.0)[0]
    assert (out - clean).abs().mean() > 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
