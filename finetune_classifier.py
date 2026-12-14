"""Task B1: fair learned baselines.  Fine-tune a COPY of the task classifier on what the receiver actually sees.

The midway autoencoder and JPEG baselines classify their outputs with a classifier trained only on clean images, so
blurry reconstructions and JPEG artefacts are out of distribution for it.  This script starts from that classifier and
fine-tunes one copy per target on the target's outputs over the training SNR range:

    ae-k16, ae-k64, ae-k256   reconstructions of the (frozen) autoencoder ae_k{k}, SNR ~ U(snr_train_db) per image
    jpeg                      JPEG + Hamming(7,4) + BPSK outputs, quality drawn per batch from jpeg.qualities,
                              SNR ~ U(snr_train_db) per image

    python finetune_classifier.py                          # all four targets
    python finetune_classifier.py --targets ae-k16 jpeg    # a subset

Each copy is saved as checkpoints/classifier_ft-<target>_seed<s>.pt (load it with --clf-tag ft-<target>), with a
training history in results/history/.  The autoencoders are loaded with --tag / --seed, the starting classifier with
--clf-tag / --clf-seed.  Training and validation splits only; the test set is not used.  Validation accuracy is
measured at SNR = 10 dB with fixed noise, for monitoring only (last-epoch weights are kept, no selection).
"""
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from semcom.channel import sample_snr_db
from semcom.data import batches, load_cifar10
from semcom.jpeg_pipeline import JPEGHammingPipeline
from semcom.methods import load_autoencoder, load_classifier
from semcom.runs import (History, add_classifier_args, add_run_args, checkpoint_path, fixed_rng, pick_seed,
                         require_checkpoint)
from semcom.utils import base_parser, get_device, load_config, path_in, set_seed

TARGETS = ("ae-k16", "ae-k64", "ae-k256", "jpeg")


def make_transform(target, cfg, tag, seed, clf, device):
    """Returns f(x, snr_db (B,), rng) -> what the receiver's classifier sees for clean images x."""
    if target.startswith("ae-k"):
        k = int(target[4:])
        ae = load_autoencoder(require_checkpoint(cfg, f"ae_k{k}", tag, seed), device)
        for p in ae.parameters():
            p.requires_grad_(False)
        return lambda x, snr, rng: ae(x, snr)
    pipes = {q: JPEGHammingPipeline(q, clf, "cpu") for q in cfg["jpeg"]["qualities"]}

    def jpeg(x, snr, rng):
        q = int(rng.choice(list(pipes)))
        out, _ = pipes[q].transmit(x.cpu(), snr.cpu())
        return out.to(device)
    return jpeg


@torch.no_grad()
def validate(clf, transform, d, device, rng, snr_db=10.0, n=2000):
    clf.eval()
    correct = 0
    with fixed_rng():
        for xb, yb in batches(d["x_val"][:n], d["y_val"][:n], 500, device):
            seen = transform(xb, torch.full((len(xb),), snr_db, device=device), rng)
            correct += (clf(seen).argmax(1) == yb).sum().item()
    return correct / min(n, len(d["x_val"]))


def finetune(target, cfg, d, base_clf, device, epochs, tag, seed, clf_seed, clf_name):
    f = cfg["finetune"]
    lo, hi = cfg["channel"]["snr_train_db"]
    set_seed(clf_seed + TARGETS.index(target))
    rng = np.random.default_rng(clf_seed + TARGETS.index(target))
    clf = copy.deepcopy(base_clf)
    for p in clf.parameters():
        p.requires_grad_(True)
    transform = make_transform(target, cfg, tag, seed, base_clf, device)
    ft_tag = f"ft-{target}"
    history = History(cfg, "classifier", ft_tag, clf_seed, epochs, sum(p.numel() for p in clf.parameters()),
                      lr=f["lr"], batch_size=f["batch_size"], start_classifier=clf_name, target=target,
                      source_tag=tag, source_seed=seed)
    acc0 = validate(clf, transform, d, device, rng)
    print(f"[{ft_tag}] before fine-tuning: val_acc@10dB {acc0:.4f}")
    opt = torch.optim.Adam(clf.parameters(), lr=f["lr"])
    steps = epochs * (len(d["x_train"]) // f["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for ep in range(epochs):
        clf.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, yb in batches(d["x_train"], d["y_train"], f["batch_size"], device, shuffle=True, aug=True, drop_last=True):
            _, snr = sample_snr_db(len(xb), lo, hi, device=device)
            with torch.no_grad():
                seen = transform(xb, snr, rng)
            loss = F.cross_entropy(clf(seen), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        acc = validate(clf, transform, d, device, rng)
        history.add(ep + 1, train_loss=tot / n, train_task=tot / n, train_w_task=tot / n, val_acc=acc,
                    val_acc_before=acc0, epoch_time_s=time.time() - t0)
        print(f"[{ft_tag}] epoch {ep + 1}/{epochs}  train_loss {tot / n:.3f}  val_acc@10dB {acc:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    path = checkpoint_path(cfg, "classifier", ft_tag, clf_seed)
    torch.save({"state_dict": clf.state_dict(), "width": base_clf.fc.in_features // 4, "tag": ft_tag,
                "seed": clf_seed, "epochs": epochs, "target": target, "start_classifier": clf_name,
                "settings": f}, path)
    print("saved", path)


def main():
    p = base_parser("task B1: fine-tune the task classifier on autoencoder / JPEG outputs")
    p.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    add_run_args(p)
    add_classifier_args(p)
    args = p.parse_args()
    cfg = load_config(args.config)
    device = get_device()
    seed, clf_seed = pick_seed(cfg, args.seed), pick_seed(cfg, args.clf_seed)
    epochs = args.epochs or cfg["finetune"]["epochs"]
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    clf_path = require_checkpoint(cfg, "classifier", args.clf_tag, clf_seed)
    base = load_classifier(clf_path, device)
    for t in args.targets:
        finetune(t, cfg, d, base, device, epochs, args.tag, seed, clf_seed, os.path.basename(clf_path))


if __name__ == "__main__":
    main()
