"""Train the task model (CIFAR-10 classifier) on clean images.
Outputs checkpoints/classifier_{tag}_seed{seed}.pt and results/history/<same name>.csv (see semcom/runs.py).

Fixed number of epochs, last-epoch weights are kept (no checkpoint selection on any split).
Prints validation accuracy each epoch; the test set is NOT used here.
"""
import time

import torch
import torch.nn.functional as F

from semcom.data import batches, load_cifar10
from semcom.models import Classifier
from semcom.runs import History, add_run_args, checkpoint_path, pick_seed
from semcom.utils import base_parser, get_device, load_config, path_in, set_seed


@torch.no_grad()
def validate(model, x, y, device, bs=500):
    """Cross-entropy and accuracy on clean images."""
    model.eval()
    loss, correct = 0.0, 0
    for xb, yb in batches(x, y, bs, device):
        logits = model(xb)
        loss += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(1) == yb).sum().item()
    return loss / len(x), correct / len(x)


def main():
    parser = base_parser("train the CIFAR-10 task classifier")
    add_run_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config)
    c = cfg["classifier"]
    epochs = args.epochs or c["epochs"]
    seed = pick_seed(cfg, args.seed)
    set_seed(seed)
    device = get_device()
    print("device:", device)

    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    model = Classifier(c["width"]).to(device)
    params = sum(p.numel() for p in model.parameters())
    print("parameters:", params)
    history = History(cfg, "classifier", args.tag, seed, epochs, params,
                      lr=c["lr"], batch_size=c["batch_size"], weight_decay=c["weight_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    steps = epochs * (len(d["x_train"]) // c["batch_size"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=steps)

    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, yb in batches(d["x_train"], d["y_train"], c["batch_size"], device, shuffle=True, aug=True, drop_last=True):
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        train_time = time.time() - t0
        val_loss, val = validate(model, d["x_val"], d["y_val"], device)
        # one loss term (cross-entropy, weight 1), so loss, task and w_task are the same number
        history.add(ep + 1, train_loss=tot / n, train_task=tot / n, train_w_task=tot / n,
                    val_loss=val_loss, val_task=val_loss, val_w_task=val_loss, val_acc=val,
                    train_time_s=train_time, epoch_time_s=time.time() - t0)
        print(f"epoch {ep + 1:2d}/{epochs}  train_loss {tot / n:.3f}  val_loss {val_loss:.3f}  val_acc {val:.4f}  "
              f"({time.time() - t0:.0f}s)")

    path = checkpoint_path(cfg, "classifier", args.tag, seed)
    torch.save({"state_dict": model.state_dict(), "width": c["width"], "tag": args.tag, "seed": seed,
                "epochs": epochs, "settings": c}, path)
    print("saved", path, "  final val_acc", f"{val:.4f}")
    print("history", history.path)


if __name__ == "__main__":
    main()
