"""Task A5: table of the loss-weight sweep (lambda, beta), from the VALIDATION numbers in the history files.

    python run_sweep.py

Every row is one training run of the variable-rate model with one weight changed (seed 0, 10 epochs); the commands are
in the README.  The score is validation accuracy at 10 dB after the last epoch (mean over the five k values, and at the
smallest and largest k).  Loss values are not compared across rows: a different lambda changes the loss itself.
The test set is not used.  mu is swept separately by plot_utility.py, because with a random k it does not change training.

Writes results/weight_sweep.csv and results/weight_sweep.md.
"""
import os

import pandas as pd

from plot_training import markdown_table
from semcom.utils import load_config, path_in

# (tag, what changed).  "base" has lambda = 10 and beta = 1e-4.
ROWS = [("no-rec", "lambda = 0 (task loss only)"), ("lam1", "lambda = 1"), ("base", "base: lambda = 10, beta = 1e-4"),
        ("lam30", "lambda = 30"), ("beta1e-3", "beta = 1e-3"), ("beta1e-2", "beta = 1e-2"),
        ("deterministic", "no sampling, beta = 0")]


def main():
    cfg = load_config()
    hist = os.path.join(path_in(cfg, "results_dir"), "history")
    out = []
    for tag, what in ROWS:
        path = os.path.join(hist, f"variable_rate_{tag}_seed0.csv")
        if not os.path.exists(path):
            print(f"skip {tag}: no history file")
            continue
        df = pd.read_csv(path)
        last = df.iloc[-1]
        out.append(dict(tag=tag, setting=what, lambda_rec=last.lambda_rec, beta_kl=last.beta_kl, epochs_done=int(last.epoch),
                        epochs_planned=int(last.epochs), val_acc_mean_k=round(100 * last.val_acc, 1),
                        val_acc_k16=round(100 * last.val_acc_k16, 1), val_acc_k256=round(100 * last.val_acc_k256, 1)))
    table = pd.DataFrame(out)
    table.to_csv(os.path.join(path_in(cfg, "results_dir"), "weight_sweep.csv"), index=False)
    with open(os.path.join(path_in(cfg, "results_dir"), "weight_sweep.md"), "w") as f:
        f.write(markdown_table(table))
    print(table.to_string(index=False))
    print("validation accuracy in % at 10 dB, last epoch, seed 0; one run per row, so differences of about a point are within noise")


if __name__ == "__main__":
    main()
