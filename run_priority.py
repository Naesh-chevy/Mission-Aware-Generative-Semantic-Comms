"""Task A7: changed condition = a mission-priority profile over CLASSES.  What does it improve, and what does it cost?

    python run_priority.py

Scenario (an assumption, stated so it can be changed): the mission cares most about vehicles, so CIFAR-10 classes
automobile (1) and truck (9) are "priority classes".  The `priority` model is the variable-rate model trained with the
task loss of those two classes weighted 5 times (train_variable.py --priority-classes 1 9 --priority-weight 5 --tag priority).
It is compared with the base model (all classes weighted equally), same seeds.

Per model, seed, k and SNR the script measures accuracy per class on the test set (same noise for all models).  The table
shows, at the middle SNR: accuracy on the priority classes, on the other eight classes, and overall, at the smallest and
largest k.  It also asks what the rule-based rate controller would send if the accuracy floor A_min applied to the
PRIORITY classes: using each model's own validation tables of priority-class accuracy it picks k per SNR for the
`standard` and `critical` profiles of config.yaml, and the table gives the mean k over the SNR grid and the share of SNRs
in outage.  The test set is used only for scoring.

Writes results/priority_per_class.csv and results/priority_table.csv / .md.
"""
import os

import numpy as np
import pandas as pd
import torch

from plot_training import markdown_table
from semcom.controller import correctness_matrix, rule_based_choice
from semcom.data import load_cifar10
from semcom.methods import load_variable_rate
from semcom.runs import find_checkpoint
from semcom.utils import get_device, load_config, path_in, set_seed

PRIORITY_CLASSES = [1, 9]
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
VARIANTS = ["base", "priority"]
SEEDS = [0, 1, 2]
NOISE_SEED = 4343


def per_class(ok, y):
    """(len(classes), n_k) accuracy per class from the (N, n_k) correctness matrix."""
    return np.array([ok[y.numpy() == c].mean(0) for c in range(10)])


def main():
    cfg, device = load_config(), get_device()
    ks, grid_eval = cfg["variable_rate"]["k_list"], cfg["channel"]["snr_eval_db"]
    table_snrs, mid = list(cfg["eval"]["table_snr_db"].values()), cfg["eval"]["table_snr_db"]["mid"]
    mu, k_max, k_cap = cfg["variable_rate"]["mu_rate"], cfg["variable_rate"]["k_max"], cfg["controller"]["k_cap"]
    set_seed(cfg["seed"])
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    others = [c for c in range(10) if c not in PRIORITY_CLASSES]
    rows, summary = [], {}
    for variant in VARIANTS:
        for seed in SEEDS:
            path = find_checkpoint(cfg, "variable_rate", variant, seed)
            if path is None:
                print(f"skip {variant} seed {seed}: no checkpoint")
                continue
            system = load_variable_rate(path, device)
            test = {}
            for g in table_snrs:
                ok = correctness_matrix(system, d["x_test"], d["y_test"], np.full(len(d["x_test"]), g), ks, device, NOISE_SEED)
                test[g] = per_class(ok, d["y_test"])                                   # (10, n_k)
                rows += [dict(variant=variant, seed=seed, snr_db=g, k=k, cls=CLASS_NAMES[c], accuracy=test[g][c, j])
                         for c in range(10) for j, k in enumerate(ks)]
            # validation table of PRIORITY-class accuracy, for the controller
            xv, yv = d["x_val"], d["y_val"]
            sel = np.isin(yv.numpy(), PRIORITY_CLASSES)
            sel_t = torch.from_numpy(sel)
            val = np.zeros((len(ks), len(grid_eval)))
            for i, g in enumerate(grid_eval):
                val[:, i] = correctness_matrix(system, xv[sel_t], yv[sel_t], np.full(sel.sum(), g), ks, device,
                                               NOISE_SEED).mean(0)
            ctrl = {}
            for name in ("standard", "critical"):
                p = cfg["controller"]["profiles"][name]
                col, outage = rule_based_choice(val, ks, p["w"], p["a_min"], mu, k_max, k_cap)
                ctrl[name] = (np.mean([ks[i] for i in col]), outage.mean())
            summary[(variant, seed)] = dict(test=test, ctrl=ctrl)
            print(f"done {variant} seed {seed}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(path_in(cfg, "results_dir"), "priority_per_class.csv"), index=False)

    def stat(variant, fn):
        v = [fn(s) for (var, _), s in summary.items() if var == variant]
        return f"{np.mean(v):.1f} +- {np.std(v):.1f}" if v else "-"

    out = []
    for variant in VARIANTS:
        n = sum(1 for (var, _) in summary if var == variant)
        if not n:
            continue
        row = dict(variant=variant, seeds=n)
        for j in (0, len(ks) - 1):
            t = lambda s, j=j: s["test"][mid][:, j]
            row[f"priority_classes_k{ks[j]}"] = stat(variant, lambda s, t=t: 100 * t(s)[PRIORITY_CLASSES].mean())
            row[f"other_classes_k{ks[j]}"] = stat(variant, lambda s, t=t: 100 * t(s)[others].mean())
            row[f"all_classes_k{ks[j]}"] = stat(variant, lambda s, t=t: 100 * t(s).mean())
        for name in ("standard", "critical"):
            row[f"mean_k_{name}"] = stat(variant, lambda s, name=name: s["ctrl"][name][0])
            row[f"outage_pct_{name}"] = stat(variant, lambda s, name=name: 100 * s["ctrl"][name][1])
        out.append(row)
    table = pd.DataFrame(out)
    table.to_csv(os.path.join(path_in(cfg, "results_dir"), "priority_table.csv"), index=False)
    with open(os.path.join(path_in(cfg, "results_dir"), "priority_table.md"), "w") as f:
        f.write(markdown_table(table))
    print(table.T.to_string(header=False))
    print(f"test accuracy in %, SNR {mid:g} dB, mean +- std over seeds; priority classes = "
          f"{', '.join(CLASS_NAMES[c] for c in PRIORITY_CLASSES)}")


if __name__ == "__main__":
    main()
