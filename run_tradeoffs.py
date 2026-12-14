"""Tasks B5 and B7: traffic sweep, "more bits vs the generative prior", and the trade-off table.  Reads CSV files only.

    python run_tradeoffs.py

Needs results/extended_baselines.csv (evaluate_extended.py --suite baselines).  Uses, if present, results/results.csv
(latency per method), results/fallback_test.csv (signalling of the fallback) and results/history/*.csv (training time).

1. Traffic (B5).  The UAV produces lambda_img images per second over a link of R real channel uses per second
   (tradeoffs.link_rate, an ASSUMED value).  A method that needs n channel uses per image can deliver at most R / n
   images per second; the rest miss their deadline.  Goodput = min(lambda_img, R / n) * accuracy = correct, on-time
   images per second.  -> goodput.csv, goodput.png
2. More bits vs the generative prior (B5, T5).  At each SNR: the best accuracy of the proposed family (fixed-k and
   variable-rate, k <= 256) and, for each conventional family, the fewest channel uses at which it reaches that
   accuracy (interpolated on a log scale between evaluated budgets; "not reached" if it never does).  Also the best
   accuracy each family reaches at any budget evaluated.  -> more_bits.csv, more_bits.md
3. Trade-offs (B7).  One row per method at tradeoffs SNR (eval.table_snr_db.mid): accuracy, channel uses, bandwidth
   ratio, transmit energy relative to proposed_k64 (unit power per channel use, so energy ~ channel uses), MACs at
   transmitter and receiver, parameters, latency (from results.csv when present), training time (history files),
   assumed signalling overhead in bits, and the costs that are NOT counted.  -> tradeoffs_table.csv/.md, pareto.png
"""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semcom.models import Autoencoder, Classifier, ProposedSystem, VariableRateSystem
from semcom.utils import load_config, path_in

PROPOSED = ("proposed", "variable_rate")
CONVENTIONAL = ("jpeg", "digital_bound", "dct_analog", "autoencoder")


def best_per_method(df):
    """One row per (method, SNR): for baselines with two classifiers keep the better one, and say which."""
    df = df.copy()
    df["classifier"] = df["classifier"].fillna("")
    idx = df.groupby(["method", "snr_db"]).accuracy.idxmax()
    return df.loc[idx]


# ------------------------------------------------------------------ 1. traffic
def goodput(cfg, df):
    t = cfg["tradeoffs"]
    R = t["link_rate"]
    rows = []
    for g in cfg["eval"]["fig2_snr_db"]:
        sub = best_per_method(df[(df.snr_db == g) & (df.channel == "awgn")])
        for _, r in sub.iterrows():
            for lam in t["image_rates"]:
                delivered = min(lam, R / r.symbols_per_sample)
                rows.append(dict(snr_db=g, method=r.method, family=r.family, classifier=r.classifier,
                                 symbols_per_sample=r.symbols_per_sample, accuracy=r.accuracy, image_rate=lam,
                                 k_cap=int(np.floor(R / lam)), on_time_fraction=delivered / lam,
                                 goodput=delivered * r.accuracy))
    gp = pd.DataFrame(rows)
    gp.to_csv(path_in(cfg, "results_dir", "goodput.csv"), index=False)
    snrs = cfg["eval"]["fig2_snr_db"]
    fig, axes = plt.subplots(1, len(snrs), figsize=(6.5 * len(snrs), 4.8), sharey=True)
    show = lambda m: (m.startswith("proposed") or m in ("variable_rate_k16", "variable_rate_k256") or
                      m.startswith("jpeg") or m in ("digital_bound_k256", "digital_bound_k1024", "digital_bound_k4096",
                                                    "dct_k64", "ae_k64"))
    for ax, g in zip(np.atleast_1d(axes), snrs):
        for m, grp in gp[(gp.snr_db == g)].groupby("method"):
            if show(m):
                ax.plot(grp.image_rate, grp.goodput, marker=".", label=f"{m} ({grp.symbols_per_sample.iloc[0]:.0f} uses)")
        lam = np.array(cfg["tradeoffs"]["image_rates"], float)
        ax.plot(lam, lam, "k:", lw=1, label="all images correct and on time")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("images per second produced (lambda_img)")
        ax.set_title(f"AWGN {g:g} dB, link rate R = {R} channel uses/s (assumed)")
        ax.grid(alpha=0.3, which="both")
    np.atleast_1d(axes)[0].set_ylabel("goodput (correct, on-time images per second)")
    np.atleast_1d(axes)[-1].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", "goodput.png"), dpi=150)
    plt.close(fig)
    return gp


# ------------------------------------------------------------------ 2. more bits vs the generative prior
def uses_to_reach(sub, target):
    """Fewest channel uses at which the accuracy-vs-uses curve (best over settings) reaches target (log interp)."""
    curve = sub.groupby("symbols_per_sample").accuracy.max().sort_index()
    best = np.maximum.accumulate(curve.to_numpy())
    x = curve.index.to_numpy(float)
    hit = np.nonzero(best >= target)[0]
    if len(hit) == 0:
        return np.nan
    j = hit[0]
    if j == 0:
        return float(x[0])
    x0, x1, y0, y1 = np.log(x[j - 1]), np.log(x[j]), best[j - 1], best[j]
    return float(np.exp(x0 + (target - y0) / (y1 - y0) * (x1 - x0))) if y1 > y0 else float(x[j])


def more_bits(cfg, df):
    rows = []
    awgn = df[(df.channel == "awgn") & (df.csi == "perfect")]
    for g in cfg["channel"]["snr_eval_db"]:
        at = awgn[awgn.snr_db == g]
        prop = at[at.family.isin(PROPOSED)]
        if prop.empty:
            continue
        b = prop.loc[prop.accuracy.idxmax()]
        row = dict(snr_db=g, proposed_best_accuracy=b.accuracy, proposed_best_method=b.method,
                   proposed_uses=b.symbols_per_sample)
        for fam in CONVENTIONAL:
            sub = at[at.family == fam]
            if sub.empty:
                continue
            need = uses_to_reach(sub, b.accuracy)
            row[f"{fam}_uses_to_match"] = need
            row[f"{fam}_ratio_to_proposed"] = need / b.symbols_per_sample if np.isfinite(need) else np.nan
            top = sub.loc[sub.accuracy.idxmax()]
            row[f"{fam}_best_accuracy"] = top.accuracy
            row[f"{fam}_best_uses"] = top.symbols_per_sample
        rows.append(row)
    mb = pd.DataFrame(rows)
    mb.to_csv(path_in(cfg, "results_dir", "more_bits.csv"), index=False)
    with open(path_in(cfg, "results_dir", "more_bits.md"), "w") as f:
        f.write("| SNR (dB) | proposed best (uses) | " + " | ".join(f"{fam}: uses to match / best acc (uses)"
                                                          for fam in CONVENTIONAL if f"{fam}_best_accuracy" in mb) + " |\n")
        f.write("|" + "---|" * (2 + sum(f"{fam}_best_accuracy" in mb for fam in CONVENTIONAL)) + "\n")
        for _, r in mb.iterrows():
            cells = [f"{r.snr_db:g}", f"{100 * r.proposed_best_accuracy:.1f}% ({r.proposed_uses:.0f})"]
            for fam in CONVENTIONAL:
                if f"{fam}_best_accuracy" not in mb:
                    continue
                need = r[f"{fam}_uses_to_match"]
                cells.append(f"{'not reached' if not np.isfinite(need) else f'{need:.0f}'} / "
                             f"{100 * r[f'{fam}_best_accuracy']:.1f}% ({r[f'{fam}_best_uses']:.0f})")
            f.write("| " + " | ".join(cells) + " |\n")
    return mb


# ------------------------------------------------------------------ 3. trade-off table
def parameter_count(cfg, family, setting):
    c = cfg
    count = lambda m: sum(p.numel() for p in m.parameters())
    clf = count(Classifier(c["classifier"]["width"]))
    if family == "proposed":
        s = ProposedSystem(int(setting), c["proposed"]["hidden"])
        return count(s.enc), count(s.rx) - count(s.rx.dec), count(s.rx.dec)
    if family == "variable_rate":
        s = VariableRateSystem(c["variable_rate"]["k_max"], c["variable_rate"]["hidden"])
        return count(s.enc), count(s.rx) - count(s.rx.dec), count(s.rx.dec)
    if family == "autoencoder":
        a = Autoencoder(int(setting))
        return count(a.enc), count(a.dec) + clf, 0
    if family in ("jpeg", "digital_bound", "dct_analog", "reference"):
        return 0, clf, 0
    return np.nan, np.nan, np.nan


def overhead_bits(cfg, family):
    o = cfg["tradeoffs"]["overhead_bits"]
    return {"proposed": 0, "variable_rate": o["k_signal"], "autoencoder": 0, "reference": 0,
            "jpeg": o["payload_length"], "digital_bound": o["payload_length"] + o["snr_feedback"],
            "dct_analog": o["dct_scale"]}.get(family, np.nan)


NOT_COUNTED = {
    "jpeg": "JPEG codec and Hamming coding operations; header assumed known",
    "digital_bound": "JPEG codec and the (ideal) channel code; header assumed known; capacity is not reachable",
    "dct_analog": "power scale factor sent as side information (counted in overhead bits, not in channel uses)",
    "proposed": "SNR estimation at the receiver",
    "variable_rate": "SNR estimation; the encoder always computes k_max numbers",
    "autoencoder": "SNR estimation at the receiver",
    "reference": "no communication",
}


def training_minutes(cfg, family, setting):
    names = {"proposed": f"proposed_k{int(setting)}", "variable_rate": "variable_rate",
             "autoencoder": f"ae_k{int(setting)}"}.get(family)
    if names is None:
        return np.nan
    files = glob.glob(os.path.join(path_in(cfg, "results_dir"), "history", f"{names}_base_seed*.csv"))
    times = []
    for f in files:
        h = pd.read_csv(f)
        col = "epoch_time_s" if "epoch_time_s" in h else ("train_time_s" if "train_time_s" in h else None)
        if col:
            times.append(h[col].sum() / 60)
    return float(np.mean(times)) if times else np.nan


def tradeoff_table(cfg, df):
    g = cfg["eval"]["table_snr_db"]["mid"]
    sub = best_per_method(df[((df.snr_db == g) | df.family.eq("reference")) & (df.channel == "awgn")])
    lat = {}
    rp = path_in(cfg, "results_dir", "results.csv")
    if os.path.exists(rp):
        r = pd.read_csv(rp)
        lat = r.groupby("method").latency_ms_median.first().to_dict()
    ref_e = sub.loc[sub.method == "proposed_k64", "symbols_per_sample"]
    ref_e = float(ref_e.iloc[0]) if len(ref_e) else 64.0
    rows = []
    for _, r in sub.iterrows():
        p_tx, p_rx, p_dec = parameter_count(cfg, r.family, r.setting)
        rows.append(dict(method=r.method, family=r.family, classifier=r.classifier, snr_db=g,
                         accuracy=r.accuracy, channel_uses=r.symbols_per_sample, bandwidth_ratio=r.bandwidth_ratio,
                         tx_energy_vs_proposed_k64=r.symbols_per_sample / ref_e, macs_tx=r.macs_tx, macs_rx=r.macs_rx,
                         params_tx=p_tx, params_rx=p_rx, params_decoder_unused_at_inference=p_dec,
                         latency_ms=lat.get(r.method, np.nan), training_min_per_seed=training_minutes(cfg, r.family, r.setting),
                         overhead_bits=overhead_bits(cfg, r.family), outage_rate=r.get("outage_rate", np.nan),
                         not_counted=NOT_COUNTED.get(r.family, "")))
    fb = path_in(cfg, "results_dir", "fallback_test.csv")
    if os.path.exists(fb):
        f = pd.read_csv(fb)
        o = cfg["tradeoffs"]["overhead_bits"]
        for _, r in f[f.policy.str.startswith("fallback") | f.policy.eq("rule_based")].iterrows():
            rows.append(dict(method=r.policy, family="variable_rate + controller", classifier="",
                             snr_db="drawn per image", accuracy=r.accuracy, channel_uses=r.mean_symbols,
                             bandwidth_ratio=r.mean_symbols / cfg["source_size"],
                             tx_energy_vs_proposed_k64=r.mean_symbols / ref_e,
                             overhead_bits=o["snr_feedback"] + o["k_signal"] + o["resend_request"] * r.mean_feedback_messages,
                             not_counted="decoder + classifier check on the regenerated image (agreement variant): "
                                         f"{r.decoder_macs_per_check:.0f} decoder MACs per check" if "agreement" in r.policy else
                                         "SNR feedback delay; extra round trips add latency"))
    t = pd.DataFrame(rows).sort_values(["family", "channel_uses"])
    t.to_csv(path_in(cfg, "results_dir", "tradeoffs_table.csv"), index=False)
    cols = ["method", "classifier", "accuracy", "channel_uses", "tx_energy_vs_proposed_k64", "macs_tx", "macs_rx",
            "params_tx", "params_rx", "latency_ms", "training_min_per_seed", "overhead_bits"]
    fmt = lambda v: "" if (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.3g}" if isinstance(v, float) else str(v))
    with open(path_in(cfg, "results_dir", "tradeoffs_table.md"), "w") as f:
        f.write(f"Trade-offs at {g:g} dB AWGN (controller rows: SNR drawn per image from the grid).\n\n")
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for _, r in t.iterrows():
            f.write("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |\n")

    # Pareto: accuracy vs channel uses and vs total MACs
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    single = t[t.snr_db == g]
    for ax, col, lab in ((axes[0], "channel_uses", "channel uses per image (log)"),
                         (axes[1], "macs_total", "MACs per image, tx + rx (log)")):
        s = single.assign(macs_total=single[["macs_tx", "macs_rx"]].sum(axis=1, min_count=1))
        s = s[np.isfinite(s[col]) & (s[col] > 0)]
        for fam, grp in s.groupby("family"):
            ax.scatter(grp[col], grp.accuracy, s=25, label=fam)
        front = s.sort_values(col)
        front = front[front.accuracy >= front.accuracy.cummax()]
        ax.plot(front[col], front.accuracy, "k--", lw=1, label="best trade-off (Pareto front)")
        ax.set_xscale("log")
        ax.set_xlabel(lab)
        ax.set_ylabel("test accuracy")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Accuracy-cost trade-offs, AWGN {g:g} dB (JPEG/digital MACs count only the classifier)")
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", "pareto.png"), dpi=150)
    plt.close(fig)
    return t


def main():
    from semcom.utils import base_parser
    cfg = load_config(base_parser("tasks B5/B7: traffic, more bits vs prior, trade-offs").parse_args().config)
    src = path_in(cfg, "results_dir", "extended_baselines.csv")
    if not os.path.exists(src):
        raise SystemExit("run `python evaluate_extended.py --suite baselines` first")
    df = pd.read_csv(src).fillna({"classifier": ""})
    goodput(cfg, df)
    mb = more_bits(cfg, df)
    tradeoff_table(cfg, df)
    print("wrote goodput.csv/.png, more_bits.csv/.md, tradeoffs_table.csv/.md, pareto.png")
    print(open(path_in(cfg, "results_dir", "more_bits.md")).read())


if __name__ == "__main__":
    main()
