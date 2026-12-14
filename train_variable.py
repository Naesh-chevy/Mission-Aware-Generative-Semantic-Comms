"""Train the VARIABLE-RATE proposed system (task A3): one model that can send any k from a list of sizes.

Same loss and receiver as train_proposed.py:

    L = L_task + lambda * L_rec + mu * k / k_max

Differences from the fixed-k version:
  * every training batch uses ONE k drawn at random from `variable_rate.k_list` in config.yaml;
  * the encoder makes k_max numbers and only the first k are sent (see VariableRateSystem in semcom/models.py).
A random k does NOT give the rate term mu * k / k_max a gradient: nothing in the loss depends on a DECISION about k.
That only happens once a controller (A4) chooses k.  The term is still computed and logged.

Outputs checkpoints/variable_rate_{tag}_seed{seed}.pt and results/history/<same name>.csv (see semcom/runs.py).
Each history row holds the usual raw and weighted loss terms (averaged over the k values) and the validation
accuracy at 10 dB for every k (val_acc_k16, ...).  val_acc is the mean of those.  Test set is not used.
"""
import time

import torch

from semcom.data import batches, load_cifar10
from semcom.models import VariableRateSystem
from semcom.runs import History, add_run_args, checkpoint_path, fixed_rng, pick_seed
from semcom.utils import base_parser, get_device, load_config, path_in, set_seed
from semcom.channel import FADINGS
from train_ae import FADING, sample_snr
from train_proposed import add_batch, proposed_loss

MODEL = "variable_rate"


def training_snr(n, lo, hi, device, fading=None):
    """One SNR (dB) per training image.

    fading: "none" (SNR uniform in dB between lo and hi, as in the other training scripts) or "rayleigh" (the
    instantaneous SNR under block fading, task B3, semcom/channel.py).  Default: the --fading option.
    """
    return sample_snr(n, lo, hi, device, fading)


@torch.no_grad()
def validate(system, d, k, device, snr_db=10.0):
    """Accuracy on the validation images when k numbers are sent at a fixed SNR."""
    system.eval()
    correct = 0
    for xb, yb in batches(d["x_val"], d["y_val"], 500, device):
        correct += (system.predict_logits(xb, snr_db, k).argmax(1) == yb).sum().item()
    return correct / len(d["x_val"])


@torch.no_grad()
def validation_loss(system, d, ks, p, device, lo, hi):
    """The training objective on the validation images, averaged over all k in `ks` (fixed noise)."""
    system.eval()
    sums = {}
    with fixed_rng():
        for k in ks:
            for xb, yb in batches(d["x_val"], d["y_val"], 500, device):
                loss, parts = proposed_loss(system(xb, training_snr(len(xb), lo, hi, device), k), xb, yb, k, p)
                add_batch(sums, loss, parts, len(xb))
    return {key: v / (len(d["x_val"]) * len(ks)) for key, v in sums.items()}


def train_one(cfg, d, device, epochs, tag, seed, opts=None):
    """opts: optional changes to the method, used by the ablations (A6), the weight sweeps (A5) and the priority
    classes (A7): lambda_rec, beta_kl, mu_rate, deterministic, no_snr_input, priority_classes, priority_weight."""
    opts = {key: x for key, x in (opts or {}).items() if x is not None and x is not False}   # keeps a value of 0.0
    v, (lo, hi) = {**cfg["variable_rate"]}, cfg["channel"]["snr_train_db"]
    for key in ("lambda_rec", "beta_kl", "mu_rate"):
        v[key] = opts.get(key, v[key])
    ks = v["k_list"]
    classes, weight = opts.get("priority_classes", []), opts.get("priority_weight", 1.0)
    settings = dict(lambda_rec=v["lambda_rec"], beta_kl=v["beta_kl"], mu_rate=v["mu_rate"],
                    deterministic=bool(opts.get("deterministic")), use_snr=not opts.get("no_snr_input"),
                    priority_classes=" ".join(map(str, classes)), priority_weight=weight if classes else 1.0)
    p = dict(v)                                                # what the loss sees (adds the class weights)
    if classes:
        p["class_weight"] = torch.tensor([weight if c in classes else 1.0 for c in range(10)], device=device)
    set_seed(seed + v["k_max"])
    system = VariableRateSystem(v["k_max"], v["hidden"], use_snr=settings["use_snr"],
                                deterministic=settings["deterministic"]).to(device)
    history = History(cfg, MODEL, tag, seed, epochs, sum(q.numel() for q in system.parameters()),
                      lr=v["lr"], batch_size=v["batch_size"], k_max=v["k_max"], hidden=v["hidden"],
                      k_list=" ".join(map(str, ks)), **settings)
    opt = torch.optim.Adam(system.parameters(), lr=v["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(d["x_train"]) // v["batch_size"]))
    for ep in range(epochs):
        system.train()
        t0, n, sums = time.time(), 0, {}
        for xb, yb in batches(d["x_train"], d["y_train"], v["batch_size"], device, shuffle=True, aug=True, drop_last=True):
            k = ks[torch.randint(len(ks), (1,)).item()]                  # one k for the whole batch
            loss, parts = proposed_loss(system(xb, training_snr(len(xb), lo, hi, device), k), xb, yb, k, p)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            add_batch(sums, loss, parts, len(xb))
            n += len(xb)
        train_time = time.time() - t0
        train = {key: x / n for key, x in sums.items()}
        acc = {k: validate(system, d, k, device) for k in ks}
        val = validation_loss(system, d, ks, p, device, lo, hi)
        history.add(ep + 1, **{f"train_{key}": x for key, x in train.items()},
                    **{f"val_{key}": x for key, x in val.items()},
                    val_acc=sum(acc.values()) / len(acc), val_acc_snr_db=10.0,
                    **{f"val_acc_k{k}": a for k, a in acc.items()},
                    train_time_s=train_time, epoch_time_s=time.time() - t0)
        per_k = "  ".join(f"k{k}:{a:.3f}" for k, a in acc.items())
        print(f"[variable rate] epoch {ep + 1:2d}/{epochs}  L_task {train['task']:.3f}  KL {train['kl']:.1f}  "
              f"val_loss {val['loss']:.3f}  val_acc@10dB {per_k}  ({time.time() - t0:.0f}s)", flush=True)
    path = checkpoint_path(cfg, MODEL, tag, seed)
    torch.save({"state_dict": system.state_dict(), "k_max": v["k_max"], "hidden": v["hidden"], "k_list": ks,
                "tag": tag, "seed": seed, "epochs": epochs, "settings": {**v, **settings},
                "use_snr": settings["use_snr"], "deterministic": settings["deterministic"]}, path)
    print("saved", path)
    print("history", history.path)


def main():
    pr = base_parser("train the variable-rate proposed system")
    add_run_args(pr)
    pr.add_argument("--lambda-rec", type=float, default=None, help="weight of the reconstruction loss (0 = task loss only)")
    pr.add_argument("--beta-kl", type=float, default=None, help="weight of the KL term inside L_rec")
    pr.add_argument("--mu-rate", type=float, default=None, help="weight of the rate term")
    pr.add_argument("--deterministic", action="store_true", help="ablation: receiver uses h = mu, no sampling")
    pr.add_argument("--no-snr-input", action="store_true", help="ablation: the receiver is not told the SNR")
    pr.add_argument("--priority-classes", type=int, nargs="*", default=None, help="A7: class ids that count more")
    pr.add_argument("--priority-weight", type=float, default=1.0, help="A7: loss weight of those classes")
    pr.add_argument("--fading", choices=FADINGS, default="none",
                    help="B3: training channel, none (AWGN) or rayleigh (block fading, use with --tag rayleigh)")
    args = pr.parse_args()
    cfg = load_config(args.config)
    FADING["mode"] = args.fading
    device = get_device()
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    opts = dict(lambda_rec=args.lambda_rec, beta_kl=args.beta_kl, mu_rate=args.mu_rate, deterministic=args.deterministic,
                no_snr_input=args.no_snr_input, priority_classes=args.priority_classes, priority_weight=args.priority_weight)
    train_one(cfg, d, device, args.epochs or cfg["variable_rate"]["epochs"], args.tag, pick_seed(cfg, args.seed), opts)


if __name__ == "__main__":
    main()
