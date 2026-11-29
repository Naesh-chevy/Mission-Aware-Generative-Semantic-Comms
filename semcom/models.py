"""Neural network modules.

Classifier       - the mission/task model (CIFAR-10 classes), trained on clean images then frozen.
ConvEncoder      - image -> k real numbers (used by BOTH learned systems, so they differ only in objective/receiver).
ConvDecoder      - vector -> image (used by the autoencoder and by the VAE receiver's regeneration branch).
Autoencoder      - task-AGNOSTIC baseline: encoder -> AWGN -> decoder, trained with MSE only.
ProposedSystem   - task-aware encoder -> AWGN -> conditional-VAE receiver with a classifier head.

All image tensors are float in [0,1], shape (B,3,32,32).
"""
import torch
import torch.nn as nn

from semcom.channel import AWGNChannel

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def conv_block(c_in, c_out):
    """Two 3x3 conv-BN-ReLU layers followed by 2x2 max-pooling (halves the resolution)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class Classifier(nn.Module):
    """Small VGG-style CNN. width=16 -> channels 16/32/64, ~10M MACs, ~90k parameters.

    Input normalisation (mean/std) lives inside the model so that callers can pass plain [0,1] images,
    including images coming out of a JPEG decoder or an autoencoder decoder.
    """

    def __init__(self, width=16, n_classes=10):
        super().__init__()
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1))
        self.features = nn.Sequential(conv_block(3, width), conv_block(width, 2 * width), conv_block(2 * width, 4 * width))
        self.fc = nn.Linear(4 * width, n_classes)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.features(x)          # (B, 4w, 4, 4)
        x = x.mean(dim=(2, 3))        # global average pooling
        return self.fc(x)             # logits


# ====================================================================== learned communication models
SNR_SCALE = 20.0   # SNR in dB is divided by this before being fed to a network (keeps the input ~[-0.25, 1])


def snr_feature(snr_db, batch, device):
    """Turn a python float / tensor SNR (dB) into a (B,1) network input."""
    s = torch.as_tensor(snr_db, dtype=torch.float32, device=device)
    return (s.reshape(-1, 1) / SNR_SCALE).expand(batch, 1)


class ConvEncoder(nn.Module):
    """Lightweight CNN: 32x32x3 image -> k real numbers (about 11M MACs for k=128).

    The output is NOT normalised here; the channel layer normalises power to 1 per symbol.
    """

    def __init__(self, k, width=32):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1), nn.BatchNorm2d(w), nn.PReLU(),                 # 32x32
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1), nn.BatchNorm2d(2 * w), nn.PReLU(),     # 16x16
            nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1), nn.BatchNorm2d(4 * w), nn.PReLU(),  # 8x8
            nn.Conv2d(4 * w, 32, 1), nn.PReLU(),                                          # cut channels before the FC
        )
        self.fc = nn.Linear(32 * 8 * 8, k)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


class ConvDecoder(nn.Module):
    """vector (in_dim) -> image in [0,1]; 8x8 -> 16x16 -> 32x32 with transposed convolutions."""

    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, 64 * 8 * 8), nn.PReLU())
        self.net = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.PReLU(),   # 16x16
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.BatchNorm2d(16), nn.PReLU(),   # 32x32
            nn.Conv2d(16, 3, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, v):
        return self.net(self.fc(v).view(-1, 64, 8, 8))


class Autoencoder(nn.Module):
    """Task-agnostic learned baseline (DeepJSCC-style): trained ONLY to reconstruct pixels (MSE).

    The decoder also receives the SNR so that, like the proposed receiver, it knows the channel quality.
    """

    def __init__(self, k, width=32):
        super().__init__()
        self.k = k
        self.enc = ConvEncoder(k, width)
        self.channel = AWGNChannel()
        self.dec = ConvDecoder(k + 1)

    def decode(self, y, snr_db):
        return self.dec(torch.cat([y, snr_feature(snr_db, y.shape[0], y.device)], dim=1))

    def forward(self, x, snr_db):
        y = self.channel(self.enc(x), snr_db)
        return self.decode(y, snr_db)


class ProposedReceiver(nn.Module):
    """Conditional VAE-style receiver with a classifier head.

    Input : noisy latent y (B,k) and the channel SNR (the "condition").
    q(h | y, snr) = N(mu, diag(exp(logvar)))      -- encoder part of the VAE, h has `hidden` dims
    classifier head : h -> class logits           -- the task output (the mission needs this)
    decoder p(x | h, snr)                         -- regenerates the image (used for the L_rec training loss,
                                                     and available if the mission wants the image back)
    At inference h = mu (deterministic) and only encoder + head are run (decoder is optional).
    """

    def __init__(self, k, hidden=64, n_classes=10):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(k + 1, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.mu = nn.Linear(256, hidden)
        self.logvar = nn.Linear(256, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, n_classes))
        self.dec = ConvDecoder(hidden + 1)

    def posterior(self, y, snr_db):
        f = self.body(torch.cat([y, snr_feature(snr_db, y.shape[0], y.device)], dim=1))
        return self.mu(f), self.logvar(f)

    def infer(self, y, snr_db):
        """Inference path: logits only, deterministic (h = mu). No decoder."""
        mu, _ = self.posterior(y, snr_db)
        return self.head(mu)

    def forward(self, y, snr_db):
        """Training path: sample h (reparameterisation trick), return logits, reconstruction, mu, logvar."""
        mu, logvar = self.posterior(y, snr_db)
        h = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        logits = self.head(h)
        recon = self.dec(torch.cat([h, snr_feature(snr_db, y.shape[0], y.device)], dim=1))
        return logits, recon, mu, logvar


class ProposedSystem(nn.Module):
    """semantic encoder -> power norm + AWGN -> conditional VAE receiver (fixed k in this midway version)."""

    def __init__(self, k, hidden=64, width=32):
        super().__init__()
        self.k = k
        self.enc = ConvEncoder(k, width)
        self.channel = AWGNChannel()
        self.rx = ProposedReceiver(k, hidden)

    def forward(self, x, snr_db):
        y = self.channel(self.enc(x), snr_db)
        return self.rx(y, snr_db)

    @torch.no_grad()
    def predict_logits(self, x, snr_db):
        self.eval()
        return self.rx.infer(self.channel(self.enc(x), snr_db), snr_db)
