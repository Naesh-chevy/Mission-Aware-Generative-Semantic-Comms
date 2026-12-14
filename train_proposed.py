"""Train the proposed system for each fixed latent size k.

    L = L_task + lambda * L_rec + mu * k / k_max

    L_task = cross-entropy of the receiver's classifier head              (mission utility)
    L_rec  = MSE(regenerated image, original image) + beta * KL(q(h|y,snr) || N(0,I))
             (the "generative" part: the receiver must also be able to regenerate the image from its latent)
    mu*k/k_max = rate (bandwidth) penalty.  With a FIXED k this is a constant: it has no gradient and does
             not change training.  It is computed and logged so the formula is implemented as specified;
             it only starts to matter when k becomes a decision (rate controller, TODO).

Encoder, channel (AWGN, per-sample SNR ~ U(snr_train_db)) and receiver are trained end to end.
Outputs checkpoints/proposed_k{k}_{tag}_seed{seed}.pt and results/history/<same name>.csv (see semcom/runs.py).
Each history row has every loss term raw (task, mse, kl, rate = k/k_max) and weighted (w_task, w_mse, w_kl,
w_rate); the weighted terms add up to the loss.
Validation: the same loss over the training SNR range with fixed noise, and accuracy at 10 dB.  Test set not used.
"""
import time

import torch
import torch.nn.functional as F

from semcom.data import batches, load_cifar10
from semcom.models import ProposedSystem
from semcom.runs import History, add_run_args, checkpoint_path, fixed_rng, pick_seed
from semcom.utils import base_parser, get_device, load_config, path_in, set_seed
from semcom.channel import FADINGS
from train_ae import FADING, sample_snr


def proposed_loss(out, xb, yb, k, p):
    """Returns total loss and a dict of its parts: raw terms, and weighted terms (w_*) that add up to the loss."""
    logits, recon, mu, logvar = out
    cw = p.get("class_weight")                    # optional per-class weights (task A7); None = every class counts equally
    l_task = F.cross_entropy(logits, yb) if cw is None else (cw[yb] * F.cross_entropy(logits, yb, reduction="none")).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()      # nats, per sample
    mse = F.mse_loss(recon, xb)
    l_rec = mse + p["beta_kl"] * kl
    rate = p["mu_rate"] * k / p["k_max"]                                         # constant for fixed k
    parts = dict(task=l_task.item(), mse=mse.item(), kl=kl.item(), rate=k / p["k_max"])
    parts.update(w_task=parts["task"], w_mse=p["lambda_rec"] * parts["mse"],
                 w_kl=p["lambda_rec"] * p["beta_kl"] * parts["kl"], w_rate=rate)
    return l_task + p["lambda_rec"] * l_rec + rate, parts


@torch.no_grad()
def validate(system, d, device, snr_db=10.0):
    system.eval()
    correct = 0
    for xb, yb in batches(d["x_val"], d["y_val"], 500, device):
        correct += (system.predict_logits(xb, snr_db).argmax(1) == yb).sum().item()
    return correct / len(d["x_val"])


def add_batch(sums, loss, parts, n):
    """Add one batch (n samples) to running per-sample sums of the loss and its parts."""
    for key, v in dict(loss=loss.item(), **parts).items():
        sums[key] = sums.get(key, 0.0) + v * n


@torch.no_grad()
def validation_loss(system, d, k, p, device, lo, hi):
    """The training objective (sampled h, SNR ~ U(lo, hi)) on the validation images.  Returns means per sample."""
    system.eval()
    sums = {}
    with fixed_rng():
        for xb, yb in batches(d["x_val"], d["y_val"], 500, device):
            loss, parts = proposed_loss(system(xb, sample_snr(len(xb), lo, hi, device)), xb, yb, k, p)
            add_batch(sums, loss, parts, len(xb))
    return {key: v / len(d["x_val"]) for key, v in sums.items()}


def train_one(k, cfg, d, device, epochs, tag, seed):
    p, (lo, hi) = cfg["proposed"], cfg["channel"]["snr_train_db"]
    set_seed(seed + k)
    system = ProposedSystem(k, p["hidden"]).to(device)
    history = History(cfg, f"proposed_k{k}", tag, seed, epochs, sum(q.numel() for q in system.parameters()),
                      lr=p["lr"], batch_size=p["batch_size"], lambda_rec=p["lambda_rec"], beta_kl=p["beta_kl"],
                      mu_rate=p["mu_rate"], k_max=p["k_max"], hidden=p["hidden"])
    opt = torch.optim.Adam(system.parameters(), lr=p["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(d["x_train"]) // p["batch_size"]))
    for ep in range(epochs):
        system.train()
        t0, n, sums = time.time(), 0, {}
        for xb, yb in batches(d["x_train"], d["y_train"], p["batch_size"], device, shuffle=True, aug=True, drop_last=True):
            loss, parts = proposed_loss(system(xb, sample_snr(len(xb), lo, hi, device)), xb, yb, k, p)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            add_batch(sums, loss, parts, len(xb))
            n += len(xb)
        train_time = time.time() - t0
        train = {key: v / n for key, v in sums.items()}
        val = validate(system, d, device)
        v = validation_loss(system, d, k, p, device, lo, hi)
        history.add(ep + 1, **{f"train_{key}": x for key, x in train.items()},
                    **{f"val_{key}": x for key, x in v.items()}, val_acc=val, val_acc_snr_db=10.0,
                    train_time_s=train_time, epoch_time_s=time.time() - t0)
        l_rec = train["mse"] + p["beta_kl"] * train["kl"]
        print(f"[proposed k={k}] epoch {ep + 1:2d}/{epochs}  L_task {train['task']:.3f}  L_rec {l_rec:.4f}  "
              f"KL {train['kl']:.1f}  rate {train['w_rate']:.3f}  val_loss {v['loss']:.3f}  val_acc@10dB {val:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    path = checkpoint_path(cfg, f"proposed_k{k}", tag, seed)
    torch.save({"state_dict": system.state_dict(), "k": k, "hidden": p["hidden"], "tag": tag, "seed": seed,
                "epochs": epochs, "settings": p}, path)
    print("saved", path)
    print("history", history.path)


def main():
    pr = base_parser("train the proposed semantic system")
    pr.add_argument("--k", type=int, nargs="*", default=None, help="only these latent sizes (default: all in config)")
    add_run_args(pr)
    pr.add_argument("--fading", choices=FADINGS, default="none",
                    help="training channel: none (AWGN) or rayleigh (block fading, use with --tag rayleigh)")
    args = pr.parse_args()
    cfg = load_config(args.config)
    FADING["mode"] = args.fading
    device = get_device()
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    seed = pick_seed(cfg, args.seed)
    for k in (args.k or cfg["proposed"]["k_list"]):
        train_one(k, cfg, d, device, args.epochs or cfg["proposed"]["epochs"], args.tag, seed)


if __name__ == "__main__":
    main()
