"""Train the task-AGNOSTIC learned baseline (autoencoder, MSE only) for each latent size k.

The SNR of every training sample is drawn from Uniform(snr_train_db), so one model covers the SNR range.
Outputs checkpoints/ae_k{k}_{tag}_seed{seed}.pt and results/history/<same name>.csv (see semcom/runs.py).
Validation: the training loss (MSE over the training SNR range, fixed noise), and for information only the pixel
MSE and the frozen classifier's accuracy on the reconstructions at 10 dB.  Test set is not used.
"""
import os
import time

import torch
import torch.nn.functional as F

from semcom.data import batches, load_cifar10
from semcom.methods import load_classifier
from semcom.models import Autoencoder
from semcom.channel import FADINGS, sample_snr_db
from semcom.runs import (History, add_classifier_args, add_run_args, checkpoint_path, fixed_rng, pick_seed,
                         require_checkpoint)
from semcom.utils import base_parser, get_device, load_config, path_in, set_seed


# Channel the models are trained on: "none" (AWGN) or "rayleigh" (block fading, task B3).  Set by --fading in each
# training script's main(); train_proposed.py and train_variable.py use this sampler too.
FADING = {"mode": "none"}


def sample_snr(n, lo, hi, device, fading=None):
    """One SNR (dB) per sample, uniform in [lo, hi].  With Rayleigh fading this is the INSTANTANEOUS SNR: the average
    SNR is uniform in [lo, hi] and each sample gets its own fade (semcom/channel.py), and the receiver is told it."""
    fading = FADING["mode"] if fading is None else fading
    if fading == "none":
        return lo + (hi - lo) * torch.rand(n, device=device)        # unchanged, so AWGN runs reproduce exactly
    return sample_snr_db(n, lo, hi, fading, device)[1]


@torch.no_grad()
def validate(ae, clf, d, device, snr_db=10.0):
    ae.eval()
    mse, correct, n = 0.0, 0, 0
    for xb, yb in batches(d["x_val"], d["y_val"], 500, device):
        rec = ae(xb, snr_db)
        mse += F.mse_loss(rec, xb, reduction="sum").item()
        correct += (clf(rec).argmax(1) == yb).sum().item()
        n += len(xb)
    return mse / (n * 3072), correct / n


@torch.no_grad()
def validation_loss(ae, d, device, lo, hi):
    """The training objective (MSE with SNR ~ U(lo, hi)) on the validation images."""
    ae.eval()
    total = 0.0
    with fixed_rng():
        for xb, _ in batches(d["x_val"], d["y_val"], 500, device):
            total += F.mse_loss(ae(xb, sample_snr(len(xb), lo, hi, device)), xb).item() * len(xb)
    return total / len(d["x_val"])


def train_one(k, cfg, d, clf, device, epochs, tag, seed, clf_name):
    a, (lo, hi) = cfg["autoencoder"], cfg["channel"]["snr_train_db"]
    set_seed(seed + k)                              # same random stream every time you rerun this k and seed
    ae = Autoencoder(k).to(device)
    history = History(cfg, f"ae_k{k}", tag, seed, epochs, sum(p.numel() for p in ae.parameters()),
                      lr=a["lr"], batch_size=a["batch_size"], classifier=clf_name)
    opt = torch.optim.Adam(ae.parameters(), lr=a["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(d["x_train"]) // a["batch_size"]))
    for ep in range(epochs):
        ae.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, _ in batches(d["x_train"], d["y_train"], a["batch_size"], device, shuffle=True, aug=True, drop_last=True):
            loss = F.mse_loss(ae(xb, sample_snr(len(xb), lo, hi, device)), xb)    # L = pixel MSE, no task information
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        train_time = time.time() - t0
        mse, acc = validate(ae, clf, d, device)
        val_loss = validation_loss(ae, d, device, lo, hi)
        # one loss term (pixel MSE, weight 1), so loss, mse and w_mse are the same number
        history.add(ep + 1, train_loss=tot / n, train_mse=tot / n, train_w_mse=tot / n,
                    val_loss=val_loss, val_mse=val_loss, val_w_mse=val_loss,
                    val_mse_10db=mse, val_acc=acc, val_acc_snr_db=10.0,
                    train_time_s=train_time, epoch_time_s=time.time() - t0)
        print(f"[AE k={k}] epoch {ep + 1:2d}/{epochs}  train_mse {tot / n:.4f}  val_loss {val_loss:.4f}  "
              f"val_mse@10dB {mse:.4f}  "
              f"val_clf_acc@10dB {acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    path = checkpoint_path(cfg, f"ae_k{k}", tag, seed)
    torch.save({"state_dict": ae.state_dict(), "k": k, "tag": tag, "seed": seed, "epochs": epochs,
                "settings": a}, path)
    print("saved", path)
    print("history", history.path)


def main():
    p = base_parser("train task-agnostic autoencoder baselines")
    p.add_argument("--k", type=int, nargs="*", default=None, help="only these latent sizes (default: all in config)")
    add_run_args(p)
    p.add_argument("--fading", choices=FADINGS, default="none",
                   help="training channel: none (AWGN) or rayleigh (block fading, use with --tag rayleigh)")
    add_classifier_args(p)
    args = p.parse_args()
    cfg = load_config(args.config)
    FADING["mode"] = args.fading
    device = get_device()
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    seed = pick_seed(cfg, args.seed)
    clf_path = require_checkpoint(cfg, "classifier", args.clf_tag, pick_seed(cfg, args.clf_seed))
    clf = load_classifier(clf_path, device)         # used only to REPORT accuracy; it is not part of the AE loss
    for k in (args.k or cfg["autoencoder"]["k_list"]):
        train_one(k, cfg, d, clf, device, args.epochs or cfg["autoencoder"]["epochs"], args.tag, seed,
                  os.path.basename(clf_path))


if __name__ == "__main__":
    main()
