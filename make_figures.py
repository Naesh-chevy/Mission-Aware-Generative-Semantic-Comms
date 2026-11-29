"""results/results.csv -> two PNG figures + slide table.  Nothing here is typed in by hand: every plotted
point is a row of the CSV produced by evaluate.py.

  results/accuracy_vs_snr.png      Figure 1: accuracy vs SNR, all three methods, one panel per latent size k (JPEG repeated in each)
  results/accuracy_vs_symbols.png  Figure 2: accuracy vs channel uses per image (log axis), at two SNRs
  results/summary_table.md/.csv    method | accuracy @ low/mid/high SNR | bandwidth ratio | latency | MACs

Colours: fixed categorical slots (proposed = blue, autoencoder = orange, JPEG = aqua); markers/line styles
give a second, non-colour encoding.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from semcom.utils import base_parser, load_config, path_in

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
JPEG_MARKERS = ["o", "s", "^", "D", "v", "P"]


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def fig1(df, cfg, out):
    ks = sorted(df[df.family == "proposed"].setting.unique())
    ref = df[df.family == "reference"].accuracy.iloc[0]
    jpegs = df[df.family == "jpeg"]
    qs = sorted(jpegs.setting.unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(max(5.2 * len(ks), 12), 5.2), sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, k in zip(axes, ks):
        for i, q in enumerate(qs):
            d = jpegs[jpegs.setting == q].sort_values("snr_db")
            bw = d.bandwidth_ratio.mean()
            ax.plot(d.snr_db, d.accuracy, color=AQUA, marker=JPEG_MARKERS[i], ms=5, lw=1.2, alpha=0.9,
                    label=f"JPEG q={int(q)} + Hamming(7,4)/BPSK  (BW ratio {bw:.2f})")
        for fam, color, mk, lab in [("autoencoder", ORANGE, "s", "task-agnostic autoencoder"),
                                    ("proposed", BLUE, "o", "proposed (task-aware + VAE receiver)")]:
            d = df[(df.family == fam) & (df.setting == k)].sort_values("snr_db")
            if len(d):
                ax.plot(d.snr_db, d.accuracy, color=color, marker=mk, ms=5, lw=2.2, label=lab)
        ax.axhline(ref, color=MUTED, ls="--", lw=1)
        ax.axhline(0.1, color=MUTED, ls=":", lw=1)
        ax.set_title(f"k = {int(k)} channel uses / image  (BW ratio {k / cfg['source_size']:.3f})")
        ax.set_xlabel("channel SNR (dB)")
        ax.set_ylim(0, 1)
        style(ax)
    ax0 = axes[0]
    ax0.set_ylabel("task accuracy (CIFAR-10 test)")
    ax0.text(df.snr_db.min(), ref + 0.01, "no channel, clean image", color=MUTED, fontsize=8, va="bottom")
    ax0.text(df.snr_db.min(), 0.11, "chance", color=MUTED, fontsize=8, va="bottom")
    h, l = ax0.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Accuracy vs SNR (AWGN)", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


def fig2(df, cfg, out):
    snrs = cfg["eval"]["fig2_snr_db"]
    ref = df[df.family == "reference"].accuracy.iloc[0]
    fig, axes = plt.subplots(1, len(snrs), figsize=(5.4 * len(snrs), 4.4), sharey=True)
    for ax, snr in zip(np.atleast_1d(axes), snrs):
        sub = df[np.isclose(df.snr_db, snr)]
        for fam, color, mk, lab in [("autoencoder", ORANGE, "s", "task-agnostic autoencoder"),
                                    ("proposed", BLUE, "o", "proposed")]:
            d = sub[sub.family == fam].sort_values("symbols_per_sample")
            ax.plot(d.symbols_per_sample, d.accuracy, color=color, marker=mk, ms=6, lw=2.2, label=lab)
            for _, r in d.iterrows():
                ax.annotate(f"k={int(r.setting)}", (r.symbols_per_sample, r.accuracy), textcoords="offset points",
                            xytext=(0, 7) if fam == "proposed" else (9, -3),
                            ha="center" if fam == "proposed" else "left", fontsize=7, color=MUTED)
        d = sub[sub.family == "jpeg"].sort_values("symbols_per_sample")
        ax.plot(d.symbols_per_sample, d.accuracy, color=AQUA, lw=1.2, alpha=0.6)
        for i, (_, r) in enumerate(d.iterrows()):
            ax.plot(r.symbols_per_sample, r.accuracy, color=AQUA, marker=JPEG_MARKERS[i], ms=7, ls="none",
                    label="JPEG + Hamming(7,4)/BPSK" if i == 0 else None)
            ax.annotate(f"q={int(r.setting)}", (r.symbols_per_sample, r.accuracy), textcoords="offset points",
                        xytext=(0, 7 if i % 2 == 0 else -13), ha="center", fontsize=7, color=MUTED)   # alternate to avoid overlap
        ax.axhline(ref, color=MUTED, ls="--", lw=1)
        ax.axhline(0.1, color=MUTED, ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_title(f"SNR = {snr:g} dB")
        ax.set_xlabel("channel uses per image (real symbols, log scale)")
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("task accuracy (CIFAR-10 test)")
    np.atleast_1d(axes)[0].text(np.atleast_1d(axes)[0].get_xlim()[0] * 1.05, ref + 0.01, "no channel, clean image",
                                color=MUTED, fontsize=8)
    np.atleast_1d(axes)[0].legend(loc="center right", frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Accuracy vs symbols sent (source = 3072 real samples)", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


def summary_table(df, cfg):
    """One row per method variant: accuracy at low/mid/high SNR, bandwidth ratio, latency, MACs."""
    t = cfg["eval"]["table_snr_db"]
    rows = []
    for name, g in df[df.family != "reference"].groupby("method", sort=False):
        r = dict(method=name)
        for tag, snr in t.items():
            m = g[np.isclose(g.snr_db, snr)]
            assert len(m) == 1, f"SNR {snr} dB missing from the evaluation grid for {name}"
            r[f"acc@{snr:g}dB ({tag})"] = m.accuracy.iloc[0]
        r["bandwidth_ratio"] = g.bandwidth_ratio.mean()      # JPEG: mean over SNRs (payload size does not depend on SNR)
        r["latency_ms"] = g.latency_ms_median.iloc[0]
        r["MACs_total_M"] = g.macs_total.iloc[0] / 1e6
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    cfg = load_config(base_parser("figures + table").parse_args().config)
    df = pd.read_csv(path_in(cfg, "results_dir", "results.csv"))
    fig1(df, cfg, path_in(cfg, "results_dir", "accuracy_vs_snr.png"))
    fig2(df, cfg, path_in(cfg, "results_dir", "accuracy_vs_symbols.png"))
    tab = summary_table(df, cfg)
    tab.to_csv(path_in(cfg, "results_dir", "summary_table.csv"), index=False)
    ref = df[df.family == "reference"].accuracy.iloc[0]
    fmt = tab.copy()
    for c in fmt.columns:
        if c.startswith("acc@"):
            fmt[c] = (100 * fmt[c]).map("{:.1f}%".format)
    fmt["bandwidth_ratio"] = fmt["bandwidth_ratio"].map("{:.4f}".format)
    fmt["latency_ms"] = fmt["latency_ms"].map("{:.2f}".format)
    fmt["MACs_total_M"] = fmt["MACs_total_M"].map("{:.2f}".format)
    md = ["| " + " | ".join(fmt.columns) + " |", "|" + "---|" * len(fmt.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in fmt.values]
    dev = df.device.iloc[0]
    note = (f"\n\nAWGN channel, CIFAR-10 test set (n={int(df.n_test.iloc[0])}). Clean-image reference accuracy "
            f"(no channel): {100 * ref:.1f}%. Latency = median ms per single image, whole chain, device={dev}. "
            f"MACs_total_M: millions of multiply-accumulates per image (JPEG row = classifier only; codec not counted). "
            f"Bandwidth ratio = real channel uses / 3072.\n")
    with open(path_in(cfg, "results_dir", "summary_table.md"), "w") as f:
        f.write("\n".join(md) + note)
    print("\n".join(md) + note)


if __name__ == "__main__":
    main()
