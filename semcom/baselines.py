"""Non-learned baselines under the same conditions as the learned methods (task B2), and channel-knowledge helpers (B3).

DCTAnalogMethod   analog (uncoded) transmission of the k lowest-frequency DCT coefficients as k real channel uses,
                  with the same per-image unit power as the learned methods.  Receiver: per-coefficient linear MMSE
                  estimate (means and variances fitted on the TRAINING split), inverse DCT, then the task classifier.
                  Side information: the per-image power scale factor a (one real number) is assumed known at the
                  receiver, like the JPEG header in the conventional baseline.
DigitalBoundMethod  JPEG over an IDEAL capacity-achieving code: an image may use at most k channel uses, which carry
                  k * C(SNR) bits with C = 0.5 * log2(1 + SNR) bits per real channel use (Shannon capacity of the real
                  AWGN channel).  The transmitter picks, per image, the largest JPEG file (over a grid of resolutions
                  and qualities) that fits; decoding is error-free when the rate is below capacity.  If no file fits,
                  the image is an OUTAGE and the receiver sees a mid-gray image.  This is a BOUND: no real code of
                  finite length reaches capacity, so real digital systems do worse.  The JPEG header is assumed known
                  (as in the conventional baseline).

predict_with_csi(method, x, snr_true, snr_told)
                  runs any method with the channel at snr_true while the receiver is told snr_told.  This is how
                  fading (perfect CSI: told = true; average-only CSI: told = average SNR) and SNR-estimation errors are
                  simulated without changing the methods.  JPEG with Hamming hard decisions does not use the SNR.
"""
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from semcom.channel import normalize_power
from semcom.jpeg_pipeline import jpeg_decode, jpeg_encode
from semcom.methods import macs_classifier

N = 32                                   # image side


def dct_matrix(n=N):
    """Orthonormal DCT-II matrix: coefficients = D @ x @ D.T, and x = D.T @ coefficients @ D."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    i = torch.arange(n, dtype=torch.float64)[None, :]
    d = torch.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    d[0] /= np.sqrt(2.0)
    return d.float()


def low_frequency_order(n=N, channels=3):
    """Flat indices into (C, n, n) sorted from low to high frequency: by u+v, then u, then colour channel.
    So the first coefficients sent are the DC terms of R, G, B, then the lowest frequencies of each channel."""
    idx = [(u + v, u, c, c * n * n + u * n + v) for c in range(channels) for u in range(n) for v in range(n)]
    return torch.tensor([t[3] for t in sorted(idx)])


class DCTAnalogMethod:
    family = "dct_analog"

    def __init__(self, k, clf, device):
        self.setting, self.name, self.k, self.device = k, f"dct_k{k}", k, device
        self.clf = clf.to(device).eval()
        self.D = dct_matrix().to(device)
        self.order = low_frequency_order()[:k].to(device)
        self.mean = self.var = None

    def coefficients(self, x):
        """(B, k) lowest-frequency DCT coefficients of images x (B, 3, 32, 32)."""
        c = self.D @ x.to(self.device) @ self.D.T
        return c.flatten(1)[:, self.order]

    @torch.no_grad()
    def fit(self, x_uint8, batch_size=1000):
        """Mean and variance of each power-normalised coefficient, from TRAINING images (uint8 (N,3,32,32))."""
        t = torch.cat([normalize_power(self.coefficients(x_uint8[i:i + batch_size].float() / 255.0))
                       for i in range(0, len(x_uint8), batch_size)])
        self.mean, self.var = t.mean(0), t.var(0)
        return self

    @torch.no_grad()
    def predict_csi(self, x, snr_true, snr_told):
        assert self.mean is not None, "call fit(x_train) first"
        s = self.coefficients(x)
        a = torch.sqrt(s.pow(2).mean(1, keepdim=True) + 1e-8)          # power scale factor (side information)
        t = s / a                                                       # unit average power over the k symbols
        sig2 = lambda snr: (10.0 ** (-torch.as_tensor(snr, dtype=torch.float32, device=self.device) / 10.0)).reshape(-1, 1)
        y = t + torch.sqrt(sig2(snr_true)) * torch.randn_like(t)
        t_hat = self.mean + self.var / (self.var + sig2(snr_told)) * (y - self.mean)    # linear MMSE per coefficient
        full = torch.zeros(len(x), 3 * N * N, device=self.device)
        full[:, self.order] = a * t_hat
        img = (self.D.T @ full.view(-1, 3, N, N) @ self.D).clamp(0, 1)
        return self.clf(img).cpu(), np.full(len(x), float(self.k))

    def predict(self, x, snr_db):
        return self.predict_csi(x, snr_db, snr_db)

    def macs(self):
        dct = 2 * 3 * N * N * N                                         # two 32x32 matrix products per channel
        return dict(tx=dct, rx=dct + macs_classifier(self.clf), note="DCT as matrix products; rx adds the classifier")


def capacity_bits(snr_db):
    """Shannon capacity of the real AWGN channel, bits per real channel use."""
    return 0.5 * np.log2(1.0 + 10.0 ** (np.asarray(snr_db, dtype=float) / 10.0))


class DigitalBoundMethod:
    family = "digital_bound"
    RESOLUTIONS = (32, 16, 8)
    QUALITIES = (5, 10, 25, 50, 75, 90)

    def __init__(self, k, clf, device, cache=None):
        self.setting, self.name, self.k, self.device = k, f"digital_bound_k{k}", k, device
        self.clf = clf.to(device).eval()
        # image bytes -> (bits per candidate, logits per candidate).  Pass one dict to all budgets to share the work.
        self.cache = {} if cache is None else cache
        self.gray_logits = None
        self.outages = self.failures = self.images_sent = 0

    @torch.no_grad()
    def _candidates(self, img_hwc):
        """Payload bits and classifier logits for every (resolution, quality) JPEG version of one image."""
        key = img_hwc.tobytes()
        if key not in self.cache:
            bits, decoded = [], []
            for r in self.RESOLUTIONS:
                small = np.asarray(Image.fromarray(img_hwc).resize((r, r), Image.BILINEAR)) if r != N else img_hwc
                for q in self.QUALITIES:
                    header, payload = jpeg_encode(small, q)
                    dec = jpeg_decode_any(header, payload, r)
                    bits.append(8 * len(payload))
                    up = torch.from_numpy(np.array(dec)).permute(2, 0, 1)[None].float() / 255.0
                    decoded.append(F.interpolate(up, size=(N, N), mode="bilinear", align_corners=False) if r != N else up)
            logits = self.clf(torch.cat(decoded).to(self.device)).cpu()
            self.cache[key] = (np.array(bits, dtype=float), logits)
        return self.cache[key]

    @torch.no_grad()
    def predict_csi(self, x, snr_true, snr_told):
        if self.gray_logits is None:
            self.gray_logits = self.clf(torch.full((1, 3, N, N), 128 / 255.0, device=self.device)).cpu()[0]
        imgs = (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        b = len(imgs)
        told = np.broadcast_to(np.asarray(torch.as_tensor(snr_told).cpu(), dtype=float), (b,))
        true = np.broadcast_to(np.asarray(torch.as_tensor(snr_true).cpu(), dtype=float), (b,))
        out = torch.empty(b, self.gray_logits.numel())
        for i, im in enumerate(imgs):
            bits, logits = self._candidates(im)
            budget = self.k * capacity_bits(told[i])                    # rate chosen from the SNR the transmitter is told
            fits = np.nonzero(bits <= budget)[0]
            if len(fits) == 0:
                self.outages += 1
                out[i] = self.gray_logits
                continue
            j = fits[np.argmax(bits[fits])]                             # the largest (best) file that fits
            if bits[j] > self.k * capacity_bits(true[i]):               # rate above the TRUE capacity: decoding fails
                self.failures += 1
                out[i] = self.gray_logits
            else:
                out[i] = logits[j]
        self.images_sent += b
        return out, np.full(b, float(self.k))

    def predict(self, x, snr_db):
        return self.predict_csi(x, snr_db, snr_db)

    def macs(self):
        return dict(tx=np.nan, rx=macs_classifier(self.clf), note="classifier only; codec and channel code not counted")


def jpeg_decode_any(header, payload, side):
    """jpeg_decode for any square size (the project's jpeg_decode checks for 32x32)."""
    if side == N:
        dec = jpeg_decode(header, payload)
        if dec is not None:
            return dec
    img = Image.open(io.BytesIO(header + payload + b"\xff\xd9")).convert("RGB")
    return np.asarray(img)


# ------------------------------------------------------------------ channel knowledge (task B3)
@torch.no_grad()
def predict_with_csi(method, x, snr_true, snr_told):
    """Run `method` with the channel at snr_true (float or (B,) tensor) while the receiver is told snr_told.
    Returns (logits on CPU, symbols per image), like method.predict."""
    fam = method.family
    if hasattr(method, "predict_csi"):
        return method.predict_csi(x, snr_true, snr_told)
    dev = getattr(method, "device", "cpu")
    x = x.to(dev)
    to_dev = lambda s: torch.as_tensor(s, dtype=torch.float32).to(dev) if torch.is_tensor(s) else s
    st, so = to_dev(snr_true), to_dev(snr_told)
    if fam == "reference":
        return method.predict(x, 0.0)
    if fam == "jpeg":                                    # hard-decision demodulation: the SNR estimate is not used
        logits, n_sym = method.predict(x, snr_true.cpu() if torch.is_tensor(snr_true) else snr_true)
        return logits, n_sym
    if fam == "autoencoder":
        ae = method.ae
        rec = ae.decode(ae.channel(ae.enc(x), st), so)
        return method.clf(rec).cpu(), np.full(len(x), float(ae.k))
    if fam == "proposed":
        s = method.sys
        s.eval()
        return s.rx.infer(s.channel(s.enc(x), st), so).cpu(), np.full(len(x), float(s.k))
    if fam == "variable_rate":
        s = method.sys
        s.eval()
        return s.rx.infer(s.receive(x, st, method.setting), so).cpu(), np.full(len(x), float(method.setting))
    raise ValueError(f"unknown method family {fam}")
