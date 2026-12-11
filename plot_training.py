"""Tasks A2 and A5 (training part): convergence curves and the weighted loss terms, from the history files only.

    python plot_training.py

Reads results/history/<model>_<tag>_seed<s>.csv (one row per epoch, written by the training scripts) and writes
    results/convergence.png          validation accuracy at 10 dB against epoch, k = 16 and k = 256, for the three learned methods
    results/loss_terms.png           the weighted loss terms of the variable-rate model against epoch (train and validation)
    results/convergence_table.csv/.md  per method: final accuracy, epochs to reach 95% of it, loss gap, time, parameters
Curves show the mean over training seeds and a band from the smallest to the largest seed.  Loss values of different
methods are not comparable (their loss functions differ), so methods are compared on validation accuracy.
Nothing here trains or evaluates anything; the test set is not used.
"""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semcom.utils import load_config, path_in

# (label, model name in the history file, column holding validation accuracy at 10 dB)
METHODS = {16: [("proposed", "proposed_k16", "val_acc"), ("autoencoder", "ae_k16", "val_acc"),
                ("variable rate", "variable_rate", "val_acc_k16")],
           256: [("proposed", "proposed_k256", "val_acc"), ("autoencoder", "ae_k256", "val_acc"),
                 ("variable rate", "variable_rate", "val_acc_k256")]}
COLOURS = {"proposed": "C0", "autoencoder": "C1", "variable rate": "C2"}
TERMS = [("w_task", "task  $L_{task}$"), ("w_mse", r"reconstruction  $\lambda\,$MSE"),
         ("w_kl", r"KL  $\lambda\beta\,$KL"), ("w_rate", r"rate  $\mu k/k_{max}$ (not a gradient term)")]


def runs(hist_dir, model, tag="base"):
    """{seed: DataFrame} of every history file of one model and tag."""
    out = {}
    for path in sorted(glob.glob(os.path.join(hist_dir, f"{model}_{tag}_seed*.csv"))):
        df = pd.read_csv(path)
        out[int(df["seed"].iloc[0])] = df
    return out


def stack(rs, column):
    """(n_seeds, n_epochs) array of one column.  Seeds with a different number of rows are cut to the shortest."""
    n = min(len(df) for df in rs.values())
    return np.array([df[column].to_numpy()[:n] for df in rs.values()])


def band(ax, y, label, colour, ls="-"):
    x = np.arange(1, y.shape[1] + 1)
    ax.plot(x, y.mean(0), color=colour, ls=ls, label=f"{label} (n={len(y)})")
    if len(y) > 1:
        ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.18)


def convergence_figure(hist_dir, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, (k, methods) in zip(axes, METHODS.items()):
        for label, model, col in methods:
            rs = runs(hist_dir, model)
            if rs:
                band(ax, stack(rs, col), label, COLOURS[label])
        ax.set_title(f"k = {k}")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("validation accuracy at 10 dB")
    fig.tight_layout()
    fig.savefig(out, dpi=170, facecolor="white")


def loss_terms_figure(hist_dir, out):
    rs = runs(hist_dir, "variable_rate")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, split in zip(axes, ["train", "val"]):
        for i, (term, label) in enumerate(TERMS):
            band(ax, stack(rs, f"{split}_{term}"), label, f"C{i}")
        ax.set_title({"train": "training batches", "val": "validation images"}[split])
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("weighted term (adds up to the loss)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=170, facecolor="white")


def epochs_to_fraction(acc, fraction=0.95):
    """First epoch (1-based) whose accuracy reaches `fraction` of the final epoch's accuracy."""
    return int(np.argmax(acc >= fraction * acc[-1])) + 1


def convergence_table(hist_dir):
    rows = []
    for k, methods in METHODS.items():
        for label, model, col in methods:
            rs = runs(hist_dir, model)
            if not rs:
                continue
            acc = stack(rs, col)
            to95 = [epochs_to_fraction(a) for a in acc]
            # the loss columns differ in meaning between methods; the gap is within one method only
            gap = stack(rs, "val_loss")[:, -1] - stack(rs, "train_loss")[:, -1]
            rows.append(dict(method=label, k=k, seeds=len(rs), epochs=acc.shape[1],
                             final_val_acc=acc[:, -1].mean(), final_val_acc_std=acc[:, -1].std(),
                             epochs_to_95pct=float(np.mean(to95)), gain_last_2_epochs=(acc[:, -1] - acc[:, -3]).mean(),
                             val_minus_train_loss=gap.mean(), train_time_min=np.mean([df["train_time_s"].sum() for df in rs.values()]) / 60,
                             params=int(next(iter(rs.values()))["params"].iloc[0])))
    return pd.DataFrame(rows)


def markdown_table(df):
    """DataFrame -> markdown text (pandas' own to_markdown needs the extra package `tabulate`)."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main():
    cfg = load_config()
    hist_dir, res = os.path.join(path_in(cfg, "results_dir"), "history"), path_in(cfg, "results_dir")
    convergence_figure(hist_dir, os.path.join(res, "convergence.png"))
    loss_terms_figure(hist_dir, os.path.join(res, "loss_terms.png"))
    table = convergence_table(hist_dir)
    table.to_csv(os.path.join(res, "convergence_table.csv"), index=False)
    shown = table.round({"final_val_acc": 4, "final_val_acc_std": 4, "epochs_to_95pct": 1, "gain_last_2_epochs": 4,
                         "val_minus_train_loss": 3, "train_time_min": 1})
    with open(os.path.join(res, "convergence_table.md"), "w") as f:
        f.write(markdown_table(shown))
    print(shown.to_string(index=False))
    flat = table[table.gain_last_2_epochs > 0.005]
    if len(flat):
        print("\nnot levelled off (validation accuracy still gained more than 0.5 points in the last 2 epochs):")
        print(flat[["method", "k", "gain_last_2_epochs"]].to_string(index=False))


if __name__ == "__main__":
    main()
