"""Task A6: ablation table.  Test accuracy, parameters and MACs of the variable-rate model and of variants with one part removed.

    python run_ablation.py

Variants (each is the base variable-rate model with ONE change; train commands are in the README):
    base           the method
    no-rec         lambda = 0: no reconstruction loss, so the receiver is trained for the task only
    deterministic  the receiver uses h = mu (no sampling) and beta = 0 (no KL term)
    no-snr         the receiver is not told the SNR (the channel still adds noise at the true SNR)
Every available seed of a variant is evaluated (checkpoints/variable_rate_<variant>_seed<s>.pt).  All variants and seeds
see the same test images and the same channel noise.  The 4th ablation, "controller removed" (a fixed k instead of the
rate controller), needs no training: it is the fixed-k policy rows of results/controller_policies.csv.

Writes results/ablation.csv (every seed, k and SNR) and results/ablation_table.csv / .md (mean and standard deviation over
seeds, and the difference to base with the same seed).  The test set is used only for scoring.
"""
import os

import numpy as np
import pandas as pd

from semcom.controller import correctness_matrix
from semcom.data import load_cifar10
from semcom.methods import VariableRateMethod, load_variable_rate
from semcom.runs import find_checkpoint
from semcom.utils import get_device, load_config, path_in, set_seed
from plot_training import markdown_table

VARIANTS = ["base", "no-rec", "deterministic", "no-snr"]
SEEDS = [0, 1, 2]
NOISE_SEED = 4242            # the same channel noise for every variant and seed


def main():
    cfg, device = load_config(), get_device()
    ks, grid = cfg["variable_rate"]["k_list"], list(cfg["eval"]["table_snr_db"].values())
    set_seed(cfg["seed"])
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    x, y = d["x_test"], d["y_test"]
    rows, cost = [], {}
    for variant in VARIANTS:
        for seed in SEEDS:
            path = find_checkpoint(cfg, "variable_rate", variant, seed)
            if path is None:
                print(f"skip {variant} seed {seed}: no checkpoint")
                continue
            system = load_variable_rate(path, device)
            for g in grid:
                right = correctness_matrix(system, x, y, np.full(len(x), g), ks, device, NOISE_SEED).mean(0)
                rows += [dict(variant=variant, seed=seed, k=k, snr_db=g, accuracy=a) for k, a in zip(ks, right)]
            m = VariableRateMethod(ks[-1], system, device).macs()
            cost[(variant, seed)] = dict(params=sum(p.numel() for p in system.parameters()), macs_rx=m["rx"])
            print(f"done {variant} seed {seed}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(path_in(cfg, "results_dir"), "ablation.csv"), index=False)

    mid = cfg["eval"]["table_snr_db"]["mid"]
    base = df[df.variant == "base"].set_index(["seed", "k", "snr_db"]).accuracy
    out = []
    for variant in VARIANTS:
        v = df[df.variant == variant]
        if v.empty:
            continue
        seeds = sorted(v.seed.unique())
        per_seed = lambda sel: v[sel(v)].groupby("seed").accuracy.mean()          # one number per seed
        row = dict(variant=variant, seeds=len(seeds))
        for k in (ks[0], ks[-1]):
            s = per_seed(lambda t, k=k: (t.k == k) & (t.snr_db == mid))
            row[f"acc_k{k}_{mid:g}dB"] = f"{100 * s.mean():.1f} +- {100 * s.std(ddof=0):.1f}"
        everything = per_seed(lambda t: t.k > 0)
        row["acc_all_cells"] = f"{100 * everything.mean():.1f} +- {100 * everything.std(ddof=0):.1f}"
        if variant != "base":
            both = [s for s in seeds if (s, ks[0], grid[0]) in base.index]
            diff = [everything[s] - df[(df.variant == "base") & (df.seed == s)].accuracy.mean() for s in both]
            row["diff_to_base_same_seed"] = (f"{100 * np.mean(diff):+.1f} (n={len(diff)})" if diff else "no base seed")
        else:
            row["diff_to_base_same_seed"] = "-"
        row["params"] = cost[(variant, seeds[0])]["params"]
        row["macs_rx"] = cost[(variant, seeds[0])]["macs_rx"]
        out.append(row)
    table = pd.DataFrame(out)
    table.to_csv(os.path.join(path_in(cfg, "results_dir"), "ablation_table.csv"), index=False)
    with open(os.path.join(path_in(cfg, "results_dir"), "ablation_table.md"), "w") as f:
        f.write(markdown_table(table))
    print(table.to_string(index=False))
    print("accuracy in %, mean +- standard deviation over seeds; 'all cells' = mean over every k and SNR in the table")


if __name__ == "__main__":
    main()
