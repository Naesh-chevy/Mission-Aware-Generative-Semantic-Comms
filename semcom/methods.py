"""One interface for every method so a single evaluation script can treat them identically.

    method.name                       e.g. "ae_k64"
    method.family                     "jpeg" | "autoencoder" | "proposed" | "variable_rate" | "reference"
    method.setting                    JPEG quality or latent size k (numeric)
    method.predict(x, snr_db)         x: float (B,3,32,32) in [0,1]  ->  (logits (B,10) on CPU, symbols (B,) numpy)
    method.macs()                     dict(tx=..., rx=..., note=...) multiply-accumulates per sample

"symbols" = real channel uses actually sent per image.
"""
import numpy as np
import torch

from semcom.jpeg_pipeline import JPEGHammingPipeline
from semcom.models import Autoencoder, Classifier, ProposedSystem, VariableRateSystem
from semcom.utils import count_macs

IMG = (1, 3, 32, 32)


def macs_classifier(clf):
    return count_macs(clf, torch.zeros(*IMG))


class CleanReference:
    """Upper-bound reference: the task classifier on the ORIGINAL image, no channel, no compression."""
    family, setting, name = "reference", np.nan, "clean_reference"

    def __init__(self, clf, device):
        self.clf, self.device = clf.to(device).eval(), device

    @torch.no_grad()
    def predict(self, x, snr_db):
        return self.clf(x.to(self.device)).cpu(), np.full(len(x), np.nan)

    def macs(self):
        return dict(tx=0, rx=macs_classifier(self.clf), note="classifier only, no communication")


class JPEGMethod(JPEGHammingPipeline):
    family = "jpeg"

    def __init__(self, quality, clf, device):
        super().__init__(quality, clf.to(device).eval(), device)
        self.setting = quality

    def predict(self, x, snr_db):
        logits, n_sym = super().predict(x, snr_db)
        return logits.cpu(), n_sym

    def macs(self):
        # JPEG/Hamming/BPSK are not neural: their (small) cost is NOT counted, only the classifier is.
        return dict(tx=np.nan, rx=macs_classifier(self.classifier), note="classifier only; codec ops not counted")


class AutoencoderMethod:
    """task-agnostic AE: image -> k symbols -> AWGN -> reconstructed image -> frozen classifier."""
    family = "autoencoder"

    def __init__(self, k, ae, clf, device):
        self.setting, self.name, self.device = k, f"ae_k{k}", device
        self.ae, self.clf = ae.to(device).eval(), clf.to(device).eval()

    @torch.no_grad()
    def predict(self, x, snr_db):
        x = x.to(self.device)
        recon = self.ae(x, snr_db)
        return self.clf(recon).cpu(), np.full(len(x), float(self.ae.k))

    def macs(self):
        tx = count_macs(self.ae.enc, torch.zeros(*IMG))
        dec = count_macs(self.ae.dec, torch.zeros(1, self.ae.k + 1))
        return dict(tx=tx, rx=dec + macs_classifier(self.clf), note="rx = AE decoder + classifier")


class ProposedMethod:
    """proposed: encoder -> k symbols -> AWGN -> VAE receiver + classifier head (no pixel reconstruction needed)."""
    family = "proposed"

    def __init__(self, k, system, device):
        self.setting, self.name, self.device = k, f"proposed_k{k}", device
        self.sys = system.to(device).eval()

    @torch.no_grad()
    def predict(self, x, snr_db):
        x = x.to(self.device)
        return self.sys.predict_logits(x, snr_db).cpu(), np.full(len(x), float(self.sys.k))

    def macs(self):
        k = self.sys.k
        tx = count_macs(self.sys.enc, torch.zeros(*IMG))
        rx = count_macs(self.sys.rx, torch.zeros(1, k), 10.0, fn=self.sys.rx.infer)   # encoder + head only
        dec = count_macs(self.sys.rx.dec, torch.zeros(1, self.sys.rx.dec.fc[0].in_features))
        return dict(tx=tx, rx=rx, note=f"rx = VAE encoder + head; optional image decoder would add {dec} MACs")


class VariableRateMethod:
    """The variable-rate proposed system used at ONE fixed k (one method per k; they share one trained model)."""
    family = "variable_rate"

    def __init__(self, k, system, device):
        self.setting, self.name, self.device = k, f"variable_rate_k{k}", device
        self.sys = system.to(device).eval()

    @torch.no_grad()
    def predict(self, x, snr_db):
        x = x.to(self.device)
        return self.sys.predict_logits(x, snr_db, self.setting).cpu(), np.full(len(x), float(self.setting))

    def macs(self):
        tx = count_macs(self.sys.enc, torch.zeros(*IMG))
        rx = count_macs(self.sys.rx, torch.zeros(1, self.sys.k_max + 1), 10.0, fn=self.sys.rx.infer)
        return dict(tx=tx, rx=rx, note="the encoder always computes k_max numbers, so tx does not fall with k; "
                                       "rx = VAE encoder + head")


# ------------------------------------------------------------------ checkpoint loading
def load_classifier(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    clf = Classifier(ck["width"])
    clf.load_state_dict(ck["state_dict"])
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf.to(device).eval()


def load_autoencoder(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    ae = Autoencoder(ck["k"])
    ae.load_state_dict(ck["state_dict"])
    return ae.to(device).eval()


def load_proposed(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    s = ProposedSystem(ck["k"], ck["hidden"])
    s.load_state_dict(ck["state_dict"])
    return s.to(device).eval()


def load_variable_rate(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    s = VariableRateSystem(ck["k_max"], ck["hidden"], use_snr=ck.get("use_snr", True),
                           deterministic=ck.get("deterministic", False))
    s.load_state_dict(ck["state_dict"])
    return s.to(device).eval()
