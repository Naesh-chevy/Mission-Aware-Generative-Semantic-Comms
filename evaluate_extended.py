"""Tasks B1-B3: every method under the same conditions, on the CIFAR-10 TEST set.

    python evaluate_extended.py --suite baselines   # B1 + B2: AWGN; frozen and fine-tuned classifiers, DCT, digital bound
    python evaluate_extended.py --suite fading      # B3: Rayleigh block fading, perfect CSI and average-only CSI
    python evaluate_extended.py --suite mismatch    # B3: SNR estimate errors, and SNRs outside the training range
    python evaluate_extended.py --suite all
    python evaluate_extended.py --plot              # only redraw the figures from the CSV files

Methods (each skipped with a message if its checkpoint is missing; the classifier is required):
    jpeg_q{q}                  JPEG + Hamming(7,4) + BPSK, classifier frozen ("frozen") or fine-tuned on JPEG ("fine-tuned")
    ae_k{k}                    autoencoder, frozen classifier or the one fine-tuned on ae_k{k} reconstructions
    proposed_k{k}              fixed-k proposed systems
    variable_rate_k{k}         the variable-rate proposed system at each k
    dct_k{k}                   analog DCT baseline (B2), frozen classifier
    digital_bound_k{n}         JPEG over an ideal capacity-achieving code with n channel uses (B2, a bound)
Fine-tuned classifiers come from finetune_classifier.py (tag ft-<target>).

Channel knowledge (CSI):
    perfect        the receiver (and the digital bound's rate choice) is told the SNR the image actually saw
    average        Rayleigh only: told the average SNR, not the fade
    error_<s>dB    AWGN: told the true SNR plus Gaussian noise with standard deviation s dB
Every method sees the same channel at each point: the fades, the SNR errors and the channel noise are seeded per
point and are the same for every method.  The SNR in every table is the AVERAGE SNR.

Outputs in results/:  extended_<suite>.csv  and the figures extended_matched_uses.png, extended_finetune.png,
extended_fading.png, extended_mismatch.png.  Columns as in results.csv, plus classifier, channel, csi, outage_rate.
"""
import json
import os
import platform
import time

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semcom.baselines import DCTAnalogMethod, DigitalBoundMethod, predict_with_csi
from semcom.channel import instantaneous_snr_db
from semcom.data import load_cifar10
from semcom.methods import (AutoencoderMethod, CleanReference, JPEGMethod, ProposedMethod, VariableRateMethod,
                            load_autoencoder, load_classifier, load_proposed, load_variable_rate)
from semcom.runs import add_classifier_args, add_run_args, find_checkpoint, pick_seed, require_checkpoint, run_name
from semcom.utils import base_parser, get_device, load_config, path_in, set_seed

SUITES = ("baselines", "fading", "mismatch")


# ------------------------------------------------------------------ methods
def build(cfg, d, device, tag, seed, clf_tag, clf_seed, suite, learned_only=False):
    """List of (method, classifier label, run info)."""
    clf_path = require_checkpoint(cfg, "classifier", clf_tag, clf_seed)
    clf = load_classifier(clf_path, device)
    out = []

    def ft_classifier(target):
        if tag != "base":                          # fine-tuned on the base models' outputs only
            return None, ""
        path = find_checkpoint(cfg, "classifier", f"ft-{target}", clf_seed)
        if path is None:
            print(f"SKIP fine-tuned classifier for {target}: run finetune_classifier.py --targets {target}")
            return None, ""
        return load_classifier(path, device), os.path.basename(path)

    def add(m, label, ckpt="", clf_file=""):
        out.append((m, label, dict(checkpoint=ckpt, classifier_file=clf_file)))

    if suite == "baselines" and not learned_only:
        add(CleanReference(clf, device), "frozen", clf_file=os.path.basename(clf_path))
    ft_jpeg, ft_jpeg_file = ft_classifier("jpeg")
    for q in ([] if learned_only else cfg["jpeg"]["qualities"]):
        add(JPEGMethod(q, clf, device), "frozen", clf_file=os.path.basename(clf_path))
        if ft_jpeg is not None:
            add(JPEGMethod(q, ft_jpeg, device), "fine-tuned", clf_file=ft_jpeg_file)
    for k in cfg["autoencoder"]["k_list"]:
        path = find_checkpoint(cfg, f"ae_k{k}", tag, seed)
        if path is None:
            print(f"SKIP ae_k{k}: no checkpoint {run_name(f'ae_k{k}', tag, seed)}.pt")
            continue
        ae = load_autoencoder(path, device)
        add(AutoencoderMethod(k, ae, clf, device), "frozen", os.path.basename(path), os.path.basename(clf_path))
        ft, ft_file = ft_classifier(f"ae-k{k}")
        if ft is not None:
            add(AutoencoderMethod(k, ae, ft, device), "fine-tuned", os.path.basename(path), ft_file)
    for k in cfg["proposed"]["k_list"]:
        path = find_checkpoint(cfg, f"proposed_k{k}", tag, seed)
        if path is None:
            print(f"SKIP proposed_k{k}: no checkpoint {run_name(f'proposed_k{k}', tag, seed)}.pt")
            continue
        add(ProposedMethod(k, load_proposed(path, device), device), "", os.path.basename(path))
    path = find_checkpoint(cfg, "variable_rate", tag, seed)
    if path is None:
        print(f"SKIP variable_rate: no checkpoint {run_name('variable_rate', tag, seed)}.pt")
    else:
        system = load_variable_rate(path, device)
        for k in cfg["variable_rate"]["k_list"]:
            add(VariableRateMethod(k, system, device), "", os.path.basename(path))
    if learned_only:
        return out
    e = cfg["extended"]
    xfit = d["x_train"][:e["dct_fit_images"]]
    for k in e["dct_k"]:
        add(DCTAnalogMethod(k, clf, device).fit(xfit), "frozen", clf_file=os.path.basename(clf_path))
    cache = {}
    budgets = e["digital_budgets"] if suite == "baselines" else [b for b in e["digital_budgets"] if b >= 256]
    for n in budgets:
        add(DigitalBoundMethod(n, clf, device, cache), "frozen", clf_file=os.path.basename(clf_path))
    return out


# ------------------------------------------------------------------ evaluation
def conditions(cfg, suite):
    """(channel, csi, list of average SNRs) to evaluate in this suite."""
    grid = cfg["channel"]["snr_eval_db"]
    if suite == "baselines":
        return [("awgn", "perfect", grid)]
    if suite == "fading":
        return [("rayleigh", "perfect", grid), ("rayleigh", "average", grid)]
    e = cfg["extended"]
    return [("awgn", f"error_{s:g}dB", grid) for s in e["snr_error_db"]] + [("awgn", "perfect", e["snr_outside_db"])]


def snr_arrays(cfg, channel, csi, avg, i, n):
    """(true SNR, told SNR) per image for point i.  The same for every method."""
    e = cfg["extended"]
    if channel == "rayleigh":
        true = instantaneous_snr_db(avg, n, "rayleigh", torch.Generator().manual_seed(e["fading_seed"] + i))
        told = true if csi == "perfect" else torch.full((n,), float(avg))
    else:
        true = torch.full((n,), float(avg))
        if csi.startswith("error_"):
            s = float(csi[6:-2])
            told = true + s * torch.randn(n, generator=torch.Generator().manual_seed(e["csi_error_seed"] + i))
        else:
            told = true
    return true, told


def eval_point(method, xt, yt, true, told, noise_seed, bs):
    torch.manual_seed(noise_seed)
    for attr in ("decode_failures", "images_sent", "outages", "failures"):
        if hasattr(method, attr):
            setattr(method, attr, 0)
    correct, syms = 0, []
    for s in range(0, len(xt), bs):
        xb, yb = xt[s:s + bs].float() / 255.0, yt[s:s + bs]
        logits, n_sym = predict_with_csi(method, xb, true[s:s + bs], told[s:s + bs])
        correct += (logits.argmax(1) == yb).sum().item()
        syms.append(n_sym)
    n = len(xt)
    acc = correct / n
    sent = max(getattr(method, "images_sent", 0), 1)
    return dict(accuracy=acc, acc_stderr=float(np.sqrt(acc * (1 - acc) / n)),
                symbols_per_sample=float(np.mean(np.concatenate(syms))),
                decode_fail_rate=method.decode_failures / sent if hasattr(method, "decode_failures") else
                (method.failures / sent if hasattr(method, "failures") else np.nan),
                outage_rate=method.outages / sent if hasattr(method, "outages") else np.nan)


def run_suite(cfg, args, d, device, suite):
    seed, clf_seed = pick_seed(cfg, args.seed), pick_seed(cfg, args.clf_seed)
    n = args.n_test or cfg["eval"]["n_test"]
    xt, yt = d["x_test"][:n], d["y_test"][:n]
    methods = build(cfg, d, device, args.tag, seed, args.clf_tag, clf_seed, suite, args.learned_only)
    rows = []
    for m, label, info in methods:
        t0 = time.time()
        macs = m.macs()
        for channel, csi, snrs in conditions(cfg, suite):
            if m.family == "reference" and (channel, csi) != ("awgn", "perfect"):
                continue
            if m.family == "jpeg" and csi == "average":          # hard decisions do not use the SNR: same as perfect
                continue
            for i, avg in enumerate([0.0] if m.family == "reference" else snrs):
                true, told = snr_arrays(cfg, channel, csi, avg, i, n)
                r = eval_point(m, xt, yt, true, told, cfg["seed"] * 1000 + i, cfg["eval"]["batch_size"])
                rows.append(dict(method=m.name, family=m.family, setting=m.setting, classifier=label,
                                 channel=channel, csi=csi, snr_db=np.nan if m.family == "reference" else avg,
                                 n_test=n, **r, bandwidth_ratio=r["symbols_per_sample"] / cfg["source_size"],
                                 macs_tx=macs["tx"], macs_rx=macs["rx"], macs_note=macs["note"],
                                 tag=args.tag, train_seed=seed, **info, device=str(device)))
        print(f"{m.name:22s} {label:10s} done in {time.time() - t0:5.0f}s", flush=True)
    df = pd.DataFrame(rows)
    sfx = "" if args.tag == "base" else f"_{args.tag}"
    out = path_in(cfg, "results_dir", f"extended_{suite}{sfx}.csv")
    df.to_csv(out, index=False)
    with open(path_in(cfg, "results_dir", f"extended_{suite}{sfx}_run_info.json"), "w") as f:
        json.dump(dict(device=str(device), torch=torch.__version__, python=platform.python_version(),
                       platform=platform.platform(), n_test=n, tag=args.tag, train_seed=seed,
                       clf_tag=args.clf_tag, clf_seed=clf_seed), f, indent=2)
    print("wrote", out)


# ------------------------------------------------------------------ figures
COLORS = dict(proposed="tab:blue", variable_rate="tab:cyan", autoencoder="tab:orange", jpeg="tab:green",
              dct_analog="tab:purple", digital_bound="tab:red", reference="gray")


def plot_matched_uses(cfg, df):
    """Accuracy against channel uses per image at two SNRs (AWGN): every method on one axis (B2)."""
    snrs = cfg["eval"]["fig2_snr_db"]
    fig, axes = plt.subplots(1, len(snrs), figsize=(6 * len(snrs), 4.5), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), snrs):
        sub = df[(df.snr_db == g) & (df.channel == "awgn") & (df.csi == "perfect")]
        for (fam, label), grp in sub.groupby(["family", "classifier"]):
            grp = grp.sort_values("symbols_per_sample")
            ls = "--" if label == "fine-tuned" else "-"
            name = fam + (f" ({label} clf)" if label else "")
            ax.plot(grp.symbols_per_sample, grp.accuracy, ls, marker="o", ms=4, color=COLORS.get(fam), label=name)
        ref = df[df.family == "reference"]
        if len(ref):
            ax.axhline(ref.accuracy.iloc[0], color="gray", ls=":", label="clean reference")
        ax.axhline(0.1, color="k", lw=0.5, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("real channel uses per image")
        ax.set_title(f"AWGN, SNR = {g:g} dB")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("test accuracy")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", "extended_matched_uses.png"), dpi=150)
    plt.close(fig)


def plot_finetune(cfg, df):
    """Frozen vs fine-tuned classifier for the AE and JPEG baselines, against SNR (B1)."""
    sub = df[df.family.isin(["autoencoder", "jpeg"]) & (df.channel == "awgn")]
    if sub.empty:
        return
    names = sorted(sub.method.unique(), key=lambda s: (s.split("_")[0], int("".join(filter(str.isdigit, s)))))
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), sharey=True, squeeze=False)
    for ax, name in zip(axes.flat, names):
        for label, ls in (("frozen", "-"), ("fine-tuned", "--")):
            g = sub[(sub.method == name) & (sub.classifier == label)].sort_values("snr_db")
            if len(g):
                ax.plot(g.snr_db, g.accuracy, ls, marker="o", ms=3, label=label)
        prop = df[(df.family == "proposed") & (df.channel == "awgn")]
        k = "".join(filter(str.isdigit, name))
        pk = prop[prop.method == f"proposed_k{k}"].sort_values("snr_db")
        if name.startswith("ae") and len(pk):
            ax.plot(pk.snr_db, pk.accuracy, color="tab:blue", lw=1, label=f"proposed_k{k}")
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.supxlabel("SNR (dB), AWGN")
    fig.supylabel("test accuracy")
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", "extended_finetune.png"), dpi=150)
    plt.close(fig)


def plot_condition(cfg, base, other, fname, title):
    """Accuracy against SNR: AWGN (solid, from the baselines suite) vs the other condition (dashed / dotted)."""
    fams = ["proposed", "variable_rate", "autoencoder", "jpeg", "dct_analog", "digital_bound"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, fam in zip(axes.flat, fams):
        b = base[(base.family == fam)]
        o = other[(other.family == fam)]
        if "classifier" in o and (o.classifier == "fine-tuned").any():
            b, o = b[b.classifier == "fine-tuned"], o[o.classifier == "fine-tuned"]
        for i, name in enumerate(sorted(o.method.unique())):
            c = plt.cm.viridis(i / max(1, o.method.nunique() - 1))
            g = b[b.method == name].sort_values("snr_db")
            ax.plot(g.snr_db, g.accuracy, "-", color=c, lw=1, label=f"{name} AWGN")
            for (csi, ls) in zip(sorted(o.csi.unique()), ("--", ":", "-.")):
                g = o[(o.method == name) & (o.csi == csi)].sort_values("snr_db")
                ax.plot(g.snr_db, g.accuracy, ls, color=c, lw=1.2, marker=".", label=f"{name} {csi}")
        ax.set_title(fam)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=5, ncol=2)
    fig.supxlabel("average SNR (dB)")
    fig.supylabel("test accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", fname), dpi=150)
    plt.close(fig)


def fading_2x2(cfg, read):
    """B3 result: models trained on AWGN (tag base) or on Rayleigh fading (tag rayleigh), each tested on both channels
    (perfect CSI), at a few average SNRs.  Same seeded fades and noise for every model."""
    names = [("baselines", "awgn", "AWGN"), ("fading", "rayleigh", "AWGN"), ("baselines_rayleigh", "awgn", "Rayleigh"),
             ("fading_rayleigh", "rayleigh", "Rayleigh")]
    if not all(os.path.exists(path_in(cfg, "results_dir", f"extended_{n}.csv")) for n, _, _ in names):
        return
    parts = []
    for n, ch, trained in names:
        df = read(n)
        df = df[df.family.isin(["autoencoder", "proposed", "variable_rate"]) & (df.csi == "perfect") &
                (df.channel == ch) & (df.classifier != "fine-tuned")]
        parts.append(df.assign(trained_on=trained, tested_on="AWGN" if ch == "awgn" else "Rayleigh"))
    t = pd.concat(parts)
    t = t[t.snr_db.isin([0.0, 10.0, 20.0])]
    tab = t.pivot_table(index=["method", "snr_db"], columns=["trained_on", "tested_on"], values="accuracy")
    tab.to_csv(path_in(cfg, "results_dir", "fading_2x2.csv"))
    cols = [("AWGN", "AWGN"), ("AWGN", "Rayleigh"), ("Rayleigh", "AWGN"), ("Rayleigh", "Rayleigh")]
    with open(path_in(cfg, "results_dir", "fading_2x2.md"), "w") as f:
        f.write("Test accuracy (%). Trained on -> tested on; average SNR; perfect CSI; AE with the frozen classifier.\n\n")
        f.write("| method | SNR (dB) | " + " | ".join(f"{a} -> {b}" for a, b in cols) + " |\n|" + "---|" * 6 + "\n")
        for (m, g), r in tab.iterrows():
            f.write(f"| {m} | {g:g} | " + " | ".join(f"{100 * r.get(c, np.nan):.1f}" for c in cols) + " |\n")
    print("wrote fading_2x2.csv/.md")


def make_plots(cfg):
    res = lambda s: path_in(cfg, "results_dir", f"extended_{s}.csv")
    if not os.path.exists(res("baselines")):
        print("no extended_baselines.csv yet")
        return
    read = lambda s: pd.read_csv(res(s)).fillna({"classifier": ""})     # "" (no classifier) is read back as NaN
    base = read("baselines")
    plot_matched_uses(cfg, base)
    plot_finetune(cfg, base)
    if os.path.exists(res("fading")):
        plot_condition(cfg, base, read("fading"), "extended_fading.png",
                       "Rayleigh block fading (dashed: perfect CSI, dotted: average-only CSI) vs AWGN (solid)")
    if os.path.exists(res("mismatch")):
        mm = read("mismatch")
        plot_condition(cfg, base, mm, "extended_mismatch.png",
                       "Receiver told a wrong SNR, and SNRs outside the training range (AWGN)")
    fading_2x2(cfg, read)
    print("figures written to", path_in(cfg, "results_dir"))


def main():
    p = base_parser("tasks B1-B3: all methods under the same conditions")
    p.add_argument("--suite", choices=SUITES + ("all",), default=None)
    p.add_argument("--plot", action="store_true", help="only redraw the figures from the CSV files")
    p.add_argument("--n_test", type=int, default=None, help="use only the first N test images (quick check)")
    p.add_argument("--learned-only", action="store_true",
                   help="only the trained models (AE, proposed, variable-rate): for a --tag such as rayleigh")
    add_run_args(p)
    add_classifier_args(p)
    args = p.parse_args()
    cfg = load_config(args.config)
    if not args.plot:
        if args.suite is None:
            p.error("give --suite or --plot")
        device = get_device()
        set_seed(cfg["seed"])
        d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
        for s in (SUITES if args.suite == "all" else (args.suite,)):
            run_suite(cfg, args, d, device, s)
    make_plots(cfg)


if __name__ == "__main__":
    main()
