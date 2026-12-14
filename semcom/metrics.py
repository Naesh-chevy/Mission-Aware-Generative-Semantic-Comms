"""Metrics beyond accuracy (task B4): reliability, source fidelity and semantic fidelity.

Reliability (is the confidence of a decision trustworthy?)
    expected_calibration_error   ECE: weighted mean gap between confidence and accuracy over equal-width bins
    reliability_bins             the bins themselves (for a reliability diagram)
    accuracy_at_coverage         accuracy on the most confident fraction c of the images (selective prediction)
    confident_wrong_rate         fraction of ALL images that are wrong with confidence >= threshold
                                 (the dangerous case for a mission decision: a wrong answer that looks trustworthy)
Source fidelity (does the regenerated image look like the original?)
    psnr                         peak signal-to-noise ratio, per image, in dB (images in [0, 1])
    ssim                         structural similarity, per image (Gaussian window 11, sigma 1.5, as Wang et al. 2004)
Semantic fidelity (does the regenerated image carry the same task meaning?)
    feature_cosine               cosine similarity of the task classifier's penultimate features, original vs regenerated
    (prediction agreement is computed in the scripts: same predicted class for original and regenerated image)

All functions take tensors or numpy arrays and return numpy values.  Confidence = largest softmax probability.
"""
import numpy as np
import torch
import torch.nn.functional as F


def _np(a):
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


def confidence_and_prediction(logits):
    """(confidence, predicted class) from logits (N, C)."""
    p = F.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=1)
    conf, pred = p.max(dim=1)
    return conf.numpy(), pred.numpy()


def reliability_bins(conf, correct, n_bins=15):
    """Equal-width confidence bins on [0, 1].  Returns a list of dicts (lo, hi, count, mean_conf, accuracy)."""
    conf, correct = _np(conf).astype(float), _np(correct).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        out.append(dict(lo=edges[b], hi=edges[b + 1], count=int(m.sum()),
                        mean_conf=float(conf[m].mean()) if m.any() else np.nan,
                        accuracy=float(correct[m].mean()) if m.any() else np.nan))
    return out


def expected_calibration_error(conf, correct, n_bins=15):
    """ECE = sum_b (n_b / N) * |accuracy_b - mean confidence_b|  (Guo et al. 2017).  0 = perfectly calibrated."""
    n = len(_np(conf))
    return float(sum(b["count"] / n * abs(b["accuracy"] - b["mean_conf"])
                     for b in reliability_bins(conf, correct, n_bins) if b["count"]))


def accuracy_at_coverage(conf, correct, coverage):
    """Accuracy on the `coverage` fraction of images with the highest confidence (the rest are rejected)."""
    conf, correct = _np(conf), _np(correct).astype(float)
    keep = max(1, int(round(coverage * len(conf))))
    order = np.argsort(-conf, kind="stable")[:keep]
    return float(correct[order].mean())


def confident_wrong_rate(conf, correct, threshold=0.9):
    """Fraction of all images that are wrong although the confidence is at least `threshold`."""
    conf, correct = _np(conf), _np(correct).astype(bool)
    return float(((conf >= threshold) & ~correct).mean())


def psnr(x, y, eps=1e-10):
    """Per-image PSNR in dB for images in [0, 1], shape (N, C, H, W)."""
    mse = (torch.as_tensor(x, dtype=torch.float32) - torch.as_tensor(y, dtype=torch.float32)).pow(2).mean(dim=(1, 2, 3))
    return _np(10.0 * torch.log10(1.0 / (mse + eps)))


def _gaussian_window(size=11, sigma=1.5):
    g = torch.exp(-(torch.arange(size, dtype=torch.float32) - (size - 1) / 2) ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]          # (1, 1, size, size)


def ssim(x, y, size=11, sigma=1.5, data_range=1.0):
    """Per-image SSIM (mean over pixels and channels), shape (N, C, H, W) in [0, data_range].
    Uses 'valid' filtering (no padding), the usual choice for small images."""
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    c = x.shape[1]
    w = _gaussian_window(size, sigma).to(x.device).expand(c, 1, size, size)
    filt = lambda t: F.conv2d(t, w, groups=c)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = filt(x), filt(y)
    sxx, syy, sxy = filt(x * x) - mx ** 2, filt(y * y) - my ** 2, filt(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return _np(s.mean(dim=(1, 2, 3)))


@torch.no_grad()
def classifier_features(clf, x):
    """Penultimate features of the project's Classifier (after global average pooling), shape (N, 4*width)."""
    z = clf.features((x - clf.mean) / clf.std)
    return z.mean(dim=(2, 3))


@torch.no_grad()
def feature_cosine(clf, x, y):
    """Per-image cosine similarity of the classifier's penultimate features for images x and y."""
    return _np(F.cosine_similarity(classifier_features(clf, x), classifier_features(clf, y), dim=1))
