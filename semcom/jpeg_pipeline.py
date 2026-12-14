"""Conventional source + channel coding baseline:

    image -> JPEG (quality q) -> Hamming(7,4) channel code -> BPSK -> AWGN
          -> hard-decision demod -> Hamming decode -> JPEG decode -> task classifier

Design choices (all deliberate simplifications, stated in the README):
* JPEG header (quantisation/Huffman tables, image size) depends only on the quality q, so we treat it
  as known to the receiver and transmit only the entropy-coded scan data.  We assert that the header
  really is identical for every image.
* The receiver knows the payload length of each image (error-free framing / side information).
* Hamming(7,4) is rate 4/7 and corrects 1 bit error per 7-bit block; decoding is hard-decision.
  (An LDPC/Turbo code would do better; Hamming keeps the code short and explainable.)
* BPSK on a real channel: 1 coded bit = 1 real channel use with unit power, so the per-symbol SNR is the
  same quantity used by the learned systems.
* If bit errors make the JPEG undecodable, the receiver substitutes a mid-gray image; the number of such
  failures is counted in `decode_failures`.
"""
import io

import numpy as np
import torch
from PIL import Image, ImageFile

from semcom.channel import AWGNChannel

ImageFile.LOAD_TRUNCATED_IMAGES = True   # let PIL decode as much as it can of a corrupted stream

# ---------------------------------------------------------------- Hamming(7,4), systematic form
# codeword = [m1 m2 m3 m4 p1 p2 p3],  p1=m1+m2+m4,  p2=m1+m3+m4,  p3=m2+m3+m4  (mod 2)
_P = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
G = np.concatenate([np.eye(4, dtype=np.uint8), _P], axis=1)          # 4x7 generator
H = np.concatenate([_P.T, np.eye(3, dtype=np.uint8)], axis=1)        # 3x7 parity check
# A single error at position j produces syndrome = column j of H.  Table: syndrome(int) -> position.
_SYNDROME_TO_POS = np.full(8, -1, dtype=np.int64)
for _j in range(7):
    _SYNDROME_TO_POS[int(H[0, _j]) * 4 + int(H[1, _j]) * 2 + int(H[2, _j])] = _j


def hamming74_encode(bits):
    """bits: 1-D uint8 array, length a multiple of 4 -> 1-D uint8 array of length 7/4 * len."""
    m = bits.reshape(-1, 4)
    return ((m @ G) % 2).astype(np.uint8).reshape(-1)


def hamming74_decode(rbits):
    """Hard-decision decode: fix up to one error per 7-bit block, return the 4 message bits per block."""
    r = rbits.reshape(-1, 7).copy()
    s = (r @ H.T) % 2
    pos = _SYNDROME_TO_POS[s[:, 0] * 4 + s[:, 1] * 2 + s[:, 2]]
    bad = np.nonzero(pos >= 0)[0]
    r[bad, pos[bad]] ^= 1
    return r[:, :4].reshape(-1)


def bpsk_modulate(bits):
    return (1.0 - 2.0 * bits.astype(np.float32))          # 0 -> +1, 1 -> -1  (unit power)


def bpsk_demodulate(y):
    return (y < 0).astype(np.uint8)                        # hard decision


# ---------------------------------------------------------------- JPEG helpers
def split_jpeg(data):
    """Split a JPEG file into (header, scan payload).  Header = all bytes up to and including the SOS
    segment; payload = entropy-coded data without the final EOI marker."""
    assert data[:2] == b"\xff\xd8"
    i = 2
    while True:
        assert data[i] == 0xFF
        marker = data[i + 1]
        length = int.from_bytes(data[i + 2:i + 4], "big")
        i += 2 + length
        if marker == 0xDA:        # start of scan: header ends here
            break
    assert data[-2:] == b"\xff\xd9"
    return data[:i], data[i:-2]


def jpeg_encode(img_hwc_uint8, quality):
    buf = io.BytesIO()
    Image.fromarray(img_hwc_uint8).save(buf, format="JPEG", quality=quality)   # default: standard Huffman tables
    return split_jpeg(buf.getvalue())


def jpeg_decode(header, payload):
    """Return an HxWx3 uint8 array, or None if the (possibly corrupted) stream cannot be decoded."""
    try:
        img = Image.open(io.BytesIO(header + payload + b"\xff\xd9")).convert("RGB")
        img.load()
        arr = np.asarray(img)
        return arr if arr.shape == (32, 32, 3) else None
    except Exception:
        return None


# ---------------------------------------------------------------- the pipeline
class JPEGHammingPipeline:
    """Implements the common method interface:  predict(x, snr_db) -> (logits, symbols_per_sample)."""

    def __init__(self, quality, classifier, device):
        self.quality = quality
        self.name = f"jpeg_q{quality}"
        self.classifier = classifier
        self.device = device
        self.channel = AWGNChannel()
        self.header = None            # known to the receiver after the first encode
        self.decode_failures = 0      # running count (reset by the caller)
        self.images_sent = 0

    # -- transmitter
    def _encode(self, imgs):
        payloads = []
        for im in imgs:
            header, payload = jpeg_encode(im, self.quality)
            if self.header is None:
                self.header = header
            assert header == self.header, "JPEG header differs between images; cannot treat it as known"
            payloads.append(payload)
        return payloads

    def transmit(self, x, snr_db):
        """x: float (B,3,32,32) in [0,1] -> (decoded images float (B,3,32,32) in [0,1], symbols (B,) array).
        snr_db: one SNR for the whole batch, or a (B,) tensor/array with one SNR per image (fading)."""
        imgs = (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        payloads = self._encode(imgs)
        # bits of every image, each zero-padded to a multiple of 4 so Hamming blocks never straddle images
        bit_lens = [8 * len(p) for p in payloads]
        padded = []
        for p, nb in zip(payloads, bit_lens):
            b = np.unpackbits(np.frombuffer(p, dtype=np.uint8))
            padded.append(np.concatenate([b, np.zeros((-nb) % 4, dtype=np.uint8)]))
        coded_lens = [len(b) // 4 * 7 for b in padded]
        coded = hamming74_encode(np.concatenate(padded))
        # channel: iid noise, so one long vector is equivalent to sending the images one by one
        sym = torch.from_numpy(bpsk_modulate(coded))[None]
        snr = torch.as_tensor(snr_db, dtype=torch.float32)
        if snr.dim() == 0:
            y = self.channel(sym, snr_db)[0].numpy()
        else:
            # one SNR per image (Rayleigh block fading, task B3): every coded bit of image i sees SNR snr_db[i].
            # BPSK symbols are +-1, so power normalisation changes nothing; add the noise directly.
            assert len(snr) == len(imgs), "give one SNR per image"
            per_bit = torch.repeat_interleave(snr, torch.as_tensor(coded_lens, dtype=torch.long))
            y = (sym[0] + torch.sqrt(10.0 ** (-per_bit / 10.0)) * torch.randn(sym.shape[1])).numpy()
        rx_bits = hamming74_decode(bpsk_demodulate(y))
        # receiver: split the bit stream back into images and JPEG-decode
        out = np.empty_like(imgs)
        offset = 0
        for i, (nb, cl) in enumerate(zip(bit_lens, coded_lens)):
            n_msg = cl // 7 * 4
            bits = rx_bits[offset:offset + n_msg][:nb]
            offset += n_msg
            dec = jpeg_decode(self.header, np.packbits(bits).tobytes())
            if dec is None:
                self.decode_failures += 1
                dec = np.full((32, 32, 3), 128, dtype=np.uint8)
            out[i] = dec
        self.images_sent += len(imgs)
        out_t = torch.from_numpy(out).permute(0, 3, 1, 2).float() / 255.0
        return out_t, np.array(coded_lens, dtype=np.float64)

    @torch.no_grad()
    def predict(self, x, snr_db):
        xr, n_sym = self.transmit(x, snr_db)
        return self.classifier(xr.to(self.device)), n_sym
