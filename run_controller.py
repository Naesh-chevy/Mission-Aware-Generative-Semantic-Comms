"""Task A4: build the rate controllers (rule-based and learned) on the validation split, score them on the test split.

    python run_controller.py                  # uses checkpoints/variable_rate_base_seed0.pt

Steps
  1. Validation tables of the variable-rate model at every k and every SNR on the grid:
     A(k, g) = accuracy and L(k, g) = cross-entropy.
  2. Rule-based controller: for each mission priority (config.yaml: controller.profiles) pick k for every SNR
     (see semcom/controller.py).
  3. Learned controller pi(k | SNR, priority): trained on the same tables with the expected cost
     w * L_task + mu * k / k_max + a penalty for accuracy below A_min.  The rate term has a real gradient here.
  4. Test scoring: every test image gets one SNR drawn from the evaluation grid (same draw for every policy), and the
     channel noise for every (image, k) is fixed.  Each policy then picks a k per image and is scored on
     accuracy, mean symbols, utility and outage rate.
Policies: fixed smallest k, fixed largest k, random k, rule-based, learned, per-image oracle (upper bound, not deployable).

Writes (results/, file names get the suffix from --tag/--seed when they are not the defaults):
    controller_val_accuracy.csv   the validation tables A(k, g) and L(k, g)
    controller_rule.csv           k chosen by the rule, and the outage flag, per (priority, SNR)
    controller_learned.csv        the same for the learned controller
    controller_learned_history.csv  training curve of the learned controller (each cost term, expected symbols)
    controller_policies.csv       test scores, per priority and policy, for all SNRs together and for each SNR alone
    controller_choice.png         chosen k against SNR for each priority
The test set is used only for scoring: neither controller sees it.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semcom.controller import (correctness_matrix, policy_columns, rule_based_choice, score, train_controller,
                               validation_tables)
from semcom.data import load_cifar10
from semcom.methods import load_variable_rate
from semcom.runs import BASE_TAG, add_run_args, checkpoint_path, pick_seed, require_checkpoint
from semcom.utils import base_parser, get_device, load_config, path_in, set_seed

POLICIES = ["fixed_smallest", "fixed_largest", "random", "rule_based", "learned", "oracle"]


def choice_rows(name, p, grid, ks, choice):
    col, outage = choice
    return [dict(priority=name, w=p["w"], a_min=p["a_min"], snr_db=g, chosen_k=ks[col[j]], outage=bool(outage[j]))
            for j, g in enumerate(grid)]


def main():
    pr = base_parser("rate controllers: build on validation, score on test")
    add_run_args(pr)
    pr.add_argument("--k-cap", type=int, default=None, help="override controller.k_cap (largest k the link allows)")
    pr.add_argument("--n_test", type=int, default=None, help="use only the first N test images (smoke test)")
    args = pr.parse_args()
    cfg, device = load_config(args.config), get_device()
    c, v = cfg["controller"], cfg["variable_rate"]
    seed = pick_seed(cfg, args.seed)
    k_cap = args.k_cap or c["k_cap"]
    ks, k_max, mu = v["k_list"], v["k_max"], v["mu_rate"]
    grid = cfg["channel"]["snr_eval_db"]
    suffix = "" if (args.tag, seed) == (BASE_TAG, cfg["seed"]) else f"_{args.tag}_seed{seed}"
    if args.k_cap:
        suffix += f"_kcap{k_cap}"
    res = lambda name: path_in(cfg, "results_dir", f"{name}{suffix}.csv")

    set_seed(cfg["seed"])
    system = load_variable_rate(require_checkpoint(cfg, "variable_rate", args.tag, seed), device)
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])

    # 1. validation tables
    val_acc, val_ce = validation_tables(system, d["x_val"], d["y_val"], grid, ks, device, c["val_noise_seed"])
    pd.DataFrame([dict(k=k, snr_db=g, val_accuracy=val_acc[i, j], val_cross_entropy=val_ce[i, j])
                  for i, k in enumerate(ks) for j, g in enumerate(grid)]).to_csv(res("controller_val_accuracy"), index=False)

    # 2. the rule, for each priority
    profiles = c["profiles"]
    rule = {name: rule_based_choice(val_acc, ks, p["w"], p["a_min"], mu, k_max, k_cap) for name, p in profiles.items()}
    pd.DataFrame([r for name, p in profiles.items() for r in choice_rows(name, p, grid, ks, rule[name])]
                 ).to_csv(res("controller_rule"), index=False)

    # 3. the learned controller: one network for the whole range of priorities
    L = c["learned"]
    ws, amins = [p["w"] for p in profiles.values()], [p["a_min"] for p in profiles.values()]
    ctrl, hist = train_controller(val_ce, val_acc, ks, grid, (min(ws), max(ws)), (min(amins), max(amins)), mu, k_max,
                                  k_cap, L["rho"], L["hidden"], L["steps"], L["batch"], L["lr"], L["seed"])
    pd.DataFrame(hist).to_csv(res("controller_learned_history"), index=False)
    learned = {name: ctrl.choose(grid, p["w"], p["a_min"], k_cap, val_acc) for name, p in profiles.items()}
    pd.DataFrame([r for name, p in profiles.items() for r in choice_rows(name, p, grid, ks, learned[name])]
                 ).to_csv(res("controller_learned"), index=False)

    # 4. test scoring.  One SNR per image, drawn once and shared by every policy.
    n = args.n_test or len(d["x_test"])
    x, y = d["x_test"][:n], d["y_test"][:n]
    rng = np.random.default_rng(c["draw_seed"])
    snr_idx = rng.integers(len(grid), size=n)
    correct = correctness_matrix(system, x, y, np.asarray(grid)[snr_idx], ks, device, c["test_noise_seed"])
    rows = []
    for name, p in profiles.items():
        for pol in POLICIES:
            choice = learned[name] if pol == "learned" else rule[name]
            cols = policy_columns(pol, snr_idx, correct, ks, choice, np.random.default_rng(c["draw_seed"] + 1), k_cap)
            for where, sel in [("all", np.ones(n, bool))] + [(g, snr_idx == j) for j, g in enumerate(grid)]:
                s = score(cols[sel], snr_idx[sel], correct[sel], ks, val_acc, p["w"], p["a_min"], mu, k_max,
                          with_outage=pol != "oracle")
                rows.append(dict(priority=name, w=p["w"], a_min=p["a_min"], policy=pol, snr_db=where, **s,
                                 bandwidth_ratio=s["mean_symbols"] / cfg["source_size"]))
    df = pd.DataFrame(rows)
    df.to_csv(res("controller_policies"), index=False)

    # figure: chosen k against SNR (solid = rule, dashed = learned)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for i, name in enumerate(profiles):
        colour = f"C{i}"
        ax.step(grid, [ks[j] for j in rule[name][0]], where="mid", marker="o", color=colour, label=f"{name} (rule)")
        ax.step(grid, [ks[j] for j in learned[name][0]], where="mid", marker="x", ls="--", color=colour,
                label=f"{name} (learned)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("k chosen")
    ax.set_yscale("log", base=2)
    ax.set_yticks(ks)
    ax.set_yticklabels(ks)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(res("x")), f"controller_choice{suffix}.png"), dpi=170, facecolor="white")

    allrows = df[df.snr_db == "all"][["priority", "policy", "accuracy", "mean_symbols", "utility", "outage_rate"]]
    print(allrows.to_string(index=False, float_format=lambda z: f"{z:.3f}"))
    print("learned controller, last training step:", {k: round(v, 4) for k, v in hist[-1].items()})
    print("checkpoint", checkpoint_path(cfg, "variable_rate", args.tag, seed))


if __name__ == "__main__":
    main()
