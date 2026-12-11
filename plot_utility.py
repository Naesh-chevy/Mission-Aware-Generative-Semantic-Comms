"""Task A5 (decision part): the utility terms against k, and a sweep of the rate weight mu.  Validation tables only.

    python plot_utility.py            # needs results/controller_val_accuracy.csv from run_controller.py

Writes
    results/utility_terms.png   for each priority (rows) and SNR (columns): the accuracy term w*A(k), the rate term
                                -mu*k/k_max and their sum U(k), against k, each as its change from k = 16.  A dot marks the k with the highest U.
    results/mu_sweep.csv/.png   for several mu: what the rule-based controller does on the validation tables.
                                mean_k = average k chosen over the SNR grid, mean_acc = average validation accuracy of
                                the chosen k, outage = share of SNRs where no k meets the accuracy floor.
Nothing is trained, and the test set is not used.  mu in config.yaml (variable_rate.mu_rate) is the value the rest of
the project uses; this sweep shows how much the decisions depend on it.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semcom.controller import rule_based_choice, utility
from semcom.utils import load_config, path_in

MU_VALUES = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
SNRS_SHOWN = [0.0, 10.0, 20.0]


def main():
    cfg = load_config()
    res = path_in(cfg, "results_dir")
    c, v = cfg["controller"], cfg["variable_rate"]
    ks, k_max, mu, k_cap, grid = v["k_list"], v["k_max"], v["mu_rate"], c["k_cap"], cfg["channel"]["snr_eval_db"]
    t = pd.read_csv(os.path.join(res, "controller_val_accuracy.csv"))
    acc = t.pivot(index="k", columns="snr_db", values="val_accuracy").loc[ks, grid].to_numpy()      # (k, snr)

    # 1. the terms against k (each shown as its change from k = 16)
    profiles = c["profiles"]
    fig, axes = plt.subplots(len(profiles), len(SNRS_SHOWN), figsize=(10, 7.5), sharex=True)
    for i, (name, p) in enumerate(profiles.items()):
        for j, g in enumerate(SNRS_SHOWN):
            ax, a = axes[i, j], acc[:, grid.index(g)]
            gain, cost = p["w"] * a, -mu * np.array(ks) / k_max
            gain, cost = gain - gain[0], cost - cost[0]                      # change relative to k = 16, so small effects show
            ax.axhline(0, color="gray", lw=0.8)
            ax.plot(ks, gain, "o-", label=r"accuracy term $w\,A(k)$")
            ax.plot(ks, cost, "s-", label=r"rate term $-\mu k/k_{max}$")
            ax.plot(ks, gain + cost, "^-", color="k", label="utility $U$")
            col, outage = rule_based_choice(acc, ks, p["w"], p["a_min"], mu, k_max, k_cap)
            best = col[grid.index(g)]
            ax.plot(ks[best], (gain + cost)[best], "o", ms=11, mfc="none", mec="r", mew=2)
            ax.set_xscale("log", base=2)
            ax.set_xticks(ks)
            ax.set_xticklabels(ks)
            ax.grid(alpha=0.3)
            ax.set_title(f"{name} (w={p['w']:g}, A_min={p['a_min']:g}), {g:g} dB" + ("  OUTAGE" if outage[grid.index(g)] else ""),
                         fontsize=8)
    axes[-1, 0].set_xlabel("k")
    fig.supylabel("change relative to k = 16")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(res, "utility_terms.png"), dpi=170, facecolor="white")

    # 2. sweep of mu
    rows = []
    for name, p in profiles.items():
        for m in MU_VALUES:
            col, outage = rule_based_choice(acc, ks, p["w"], p["a_min"], m, k_max, k_cap)
            rows.append(dict(priority=name, mu=m, mean_k=np.mean([ks[i] for i in col]),
                             mean_acc=np.mean([acc[i, g] for g, i in enumerate(col)]), outage=outage.mean()))
    sweep = pd.DataFrame(rows)
    sweep.to_csv(os.path.join(res, "mu_sweep.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for name in profiles:
        s = sweep[sweep.priority == name]
        axes[0].plot(s.mu.replace(0, 0.01), s.mean_k, "o-", label=name)
        axes[1].plot(s.mean_k, s.mean_acc, "o-", label=name)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"$\mu$ (0 drawn at 0.01)")
    axes[0].set_ylabel("mean k chosen")
    axes[1].set_xlabel("mean k chosen")
    axes[1].set_ylabel("mean validation accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(res, "mu_sweep.png"), dpi=170, facecolor="white")
    print(sweep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
