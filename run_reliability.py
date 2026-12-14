"""Tasks B4 and B6: reliability and fidelity metrics, hallucination failure cases, and a confidence fallback.

    python run_reliability.py              # all three parts
    python run_reliability.py --part metrics|failures|fallback

Part 1, metrics (test set, AWGN, every SNR of the grid), for the proposed fixed-k models, the variable-rate model at
each k, the autoencoders (frozen and, if present, fine-tuned classifier) and JPEG:
    accuracy, ECE, confident-but-wrong rate (confidence >= reliability.conf_threshold), accuracy at coverage,
    PSNR and SSIM of the image the receiver regenerates, semantic fidelity (cosine similarity of the task classifier's
    features, original vs regenerated; agreement of the classifier's predictions on the two images), and AUROC of
    PSNR, SSIM, feature similarity and confidence as predictors of a correct decision (0.5 = no better than chance).
    For the proposed systems the "regenerated image" is the VAE receiver's decoder output from h = mu; it is NOT used
    for the decision (the head decides), so this measures whether the latent keeps the image, not what the head uses.
    -> results/reliability_metrics.csv, reliability_diagram.png, fidelity_vs_accuracy.png

Part 2, failure cases: confident-but-wrong decisions of the variable-rate model at k = 16 and 0 dB, shown with the
original image, the regenerated image, the true label, the head's label and confidence, and the classifier's label
for the regenerated image.  -> results/failure_cases.png, failure_cases.csv

Part 3, fallback (variable-rate model): send the first k of reliability.ladder; if the head's confidence is below a
threshold tau (and, in the "agreement" variant, also if the head disagrees with the classifier on the regenerated
image), ask for the next k.  At the last k a low-confidence answer is delivered but FLAGGED as unreliable.
Every image gets one SNR drawn from the evaluation grid.  tau is chosen on the VALIDATION split to maximise the
utility of the controller profile reliability.profile, U = w * accuracy - mu * mean symbols / k_max, with symbols
counted as every symbol sent (a resend sends the new k in full).  The test split is used only for scoring, with the
same noise for every policy.  Compared with fixed k, the rule-based controller (open loop, from the same validation
tables), and the rule followed by the fallback.
    -> results/fallback_val_sweep.csv, fallback_test.csv, fallback_tradeoff.png
"""
import os

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semcom.controller import rule_based_choice
from semcom.data import batches, load_cifar10
from semcom.metrics import (accuracy_at_coverage, confidence_and_prediction, confident_wrong_rate,
                            expected_calibration_error, feature_cosine, psnr, reliability_bins, ssim)
from semcom.methods import load_autoencoder, load_classifier, load_proposed, load_variable_rate
from semcom.models import snr_feature
from semcom.runs import add_classifier_args, add_run_args, find_checkpoint, fixed_rng, pick_seed, require_checkpoint
from semcom.utils import base_parser, count_macs, get_device, load_config, path_in, set_seed

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def auroc(score, correct):
    """Area under the ROC curve of `score` for telling correct from wrong decisions (ties count half)."""
    score, correct = np.asarray(score, float), np.asarray(correct, bool)
    pos, neg = correct.sum(), (~correct).sum()
    if pos == 0 or neg == 0:
        return np.nan
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[correct].sum() - pos * (pos + 1) / 2) / (pos * neg))


# ------------------------------------------------------------------ one pass of a method: decisions + regenerated image
def proposed_pass(system, x, snr, k=None):
    """(logits of the head, regenerated image) for the fixed-k (k=None) or variable-rate system."""
    system.eval()
    y = system.channel(system.enc(x), snr) if k is None else system.receive(x, snr, k)
    rx = system.rx
    mu, _ = rx.posterior(y, snr)
    regen = rx.dec(torch.cat([mu, rx.snr_input(snr, len(x), x.device)], dim=1))
    return rx.head(mu), regen


@torch.no_grad()
def collect(kind, obj, clf, x8, y, snr, device, bs):
    """Per-image arrays for one (method, SNR): correct, confidence, psnr, ssim, feature cosine, agreements."""
    out = {key: [] for key in ("correct", "conf", "psnr", "ssim", "fcos", "regen_correct", "agree_clean",
                               "agree_head")}
    for xb, yb in batches(x8, y, bs, device):
        if kind in ("proposed", "variable_rate"):
            logits, regen = proposed_pass(obj, xb, snr, None if kind == "proposed" else obj.k_eval)
        elif kind == "autoencoder":
            ae, ac = obj
            regen = ae(xb, snr)
            logits = ac(regen)
        else:                                                      # jpeg
            regen, _ = obj.transmit(xb.cpu(), snr)
            regen = regen.to(device)
            logits = obj.classifier(regen)
        conf, pred = confidence_and_prediction(logits.cpu())
        regen_pred = clf(regen).argmax(1).cpu().numpy()
        clean_pred = clf(xb).argmax(1).cpu().numpy()
        yb = yb.cpu().numpy()
        out["correct"].append(pred == yb)
        out["conf"].append(conf)
        out["psnr"].append(psnr(xb.cpu(), regen.cpu()))
        out["ssim"].append(ssim(xb.cpu(), regen.cpu()))
        out["fcos"].append(feature_cosine(clf, xb, regen))
        out["regen_correct"].append(regen_pred == yb)
        out["agree_clean"].append(regen_pred == clean_pred)
        out["agree_head"].append(regen_pred == pred)
    return {key: np.concatenate(v) for key, v in out.items()}


def metric_row(a, rcfg):
    r = dict(accuracy=a["correct"].mean(), mean_conf=a["conf"].mean(),
             ece=expected_calibration_error(a["conf"], a["correct"], rcfg["n_bins"]),
             confident_wrong_rate=confident_wrong_rate(a["conf"], a["correct"], rcfg["conf_threshold"]),
             psnr_db=a["psnr"].mean(), ssim=a["ssim"].mean(), feature_cosine=a["fcos"].mean(),
             regen_classifier_accuracy=a["regen_correct"].mean(), agree_regen_vs_clean=a["agree_clean"].mean(),
             agree_head_vs_regen=a["agree_head"].mean(),
             auroc_conf=auroc(a["conf"], a["correct"]), auroc_psnr=auroc(a["psnr"], a["correct"]),
             auroc_ssim=auroc(a["ssim"], a["correct"]), auroc_feature_cosine=auroc(a["fcos"], a["correct"]))
    for c in rcfg["coverages"]:
        r[f"acc_at_cov{int(round(100 * c))}"] = accuracy_at_coverage(a["conf"], a["correct"], c)
    return r


def load_models(cfg, args, device, clf):
    seed, clf_seed = pick_seed(cfg, args.seed), pick_seed(cfg, args.clf_seed)
    models = []
    for k in cfg["proposed"]["k_list"]:
        p = find_checkpoint(cfg, f"proposed_k{k}", args.tag, seed)
        if p:
            models.append((f"proposed_k{k}", "proposed", k, "", load_proposed(p, device)))
    p = find_checkpoint(cfg, "variable_rate", args.tag, seed)
    vr = load_variable_rate(p, device) if p else None
    if vr is not None:
        for k in cfg["variable_rate"]["k_list"]:
            models.append((f"variable_rate_k{k}", "variable_rate", k, "", vr))
    for k in cfg["autoencoder"]["k_list"]:
        p = find_checkpoint(cfg, f"ae_k{k}", args.tag, seed)
        if not p:
            continue
        ae = load_autoencoder(p, device)
        models.append((f"ae_k{k}", "autoencoder", k, "frozen", (ae, clf)))
        f = find_checkpoint(cfg, "classifier", f"ft-ae-k{k}", clf_seed)
        if f:
            models.append((f"ae_k{k}", "autoencoder", k, "fine-tuned", (ae, load_classifier(f, device))))
    from semcom.jpeg_pipeline import JPEGHammingPipeline
    for q in cfg["jpeg"]["qualities"]:
        models.append((f"jpeg_q{q}", "jpeg", q, "frozen", JPEGHammingPipeline(q, clf, device)))
    return models, vr


# ------------------------------------------------------------------ part 1
def part_metrics(cfg, args, d, device, clf):
    rcfg, n = cfg["reliability"], args.n_test or cfg["eval"]["n_test"]
    xt, yt = d["x_test"][:n], d["y_test"][:n]
    models, _ = load_models(cfg, args, device, clf)
    rows, diag = [], {}
    for name, kind, k, label, obj in models:
        if kind == "variable_rate":
            obj.k_eval = k
        for i, g in enumerate(cfg["channel"]["snr_eval_db"]):
            torch.manual_seed(cfg["seed"] * 1000 + i)
            a = collect(kind, obj, clf, xt, yt, g, device, cfg["eval"]["batch_size"])
            rows.append(dict(method=name, family=kind, setting=k, classifier=label, snr_db=g, n_test=n,
                             **metric_row(a, rcfg)))
            if name in ("proposed_k64", "variable_rate_k16", "ae_k64") and g in (0.0, 10.0) and label != "fine-tuned":
                diag[(name, g)] = reliability_bins(a["conf"], a["correct"], rcfg["n_bins"])
        print(f"metrics {name:20s} {label:10s} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path_in(cfg, "results_dir", "reliability_metrics.csv"), index=False)

    # reliability diagram
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
    for (name, g), bins in diag.items():
        b = [x for x in bins if x["count"] >= 20]
        ax.plot([x["mean_conf"] for x in b], [x["accuracy"] for x in b], marker="o", ms=3, label=f"{name}, {g:g} dB")
    ax.set_xlabel("confidence (largest softmax probability)")
    ax.set_ylabel("accuracy in the bin")
    ax.set_title("Reliability diagram (test, AWGN)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", "reliability_diagram.png"), dpi=150)
    plt.close(fig)

    # fidelity vs task accuracy: one point per (method, SNR)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col, lab in zip(axes, ("psnr_db", "ssim", "feature_cosine"),
                            ("PSNR of regenerated image (dB)", "SSIM", "feature cosine similarity")):
        for (fam, label), g in df.groupby(["family", "classifier"]):
            ax.scatter(g[col], g.accuracy, s=12, label=fam + (f" ({label})" if label else ""))
        ax.set_xlabel(lab)
        ax.set_ylabel("task accuracy")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Source fidelity vs task accuracy (each point: one method at one SNR)")
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", "fidelity_vs_accuracy.png"), dpi=150)
    plt.close(fig)
    print("wrote reliability_metrics.csv, reliability_diagram.png, fidelity_vs_accuracy.png")


# ------------------------------------------------------------------ part 2
@torch.no_grad()
def part_failures(cfg, args, d, device, clf, k=16, snr=0.0):
    _, vr = load_models(cfg, args, device, clf)
    if vr is None:
        print("SKIP failures: no variable_rate checkpoint")
        return
    rcfg, n = cfg["reliability"], args.n_test or cfg["eval"]["n_test"]
    xt, yt = d["x_test"][:n].float() / 255.0, d["y_test"][:n]
    torch.manual_seed(cfg["seed"])
    rows, shown = [], []
    for s in range(0, n, 500):
        xb, yb = xt[s:s + 500].to(device), yt[s:s + 500]
        logits, regen = proposed_pass(vr, xb, snr, k)
        conf, pred = confidence_and_prediction(logits.cpu())
        rpred = clf(regen).argmax(1).cpu().numpy()
        for j in np.nonzero((conf >= rcfg["conf_threshold"]) & (pred != yb.numpy()))[0]:
            rows.append(dict(index=s + j, true=CLASSES[yb[j]], head=CLASSES[pred[j]], confidence=float(conf[j]),
                             regen_classifier=CLASSES[rpred[j]], regen_agrees_with_head=bool(rpred[j] == pred[j]),
                             psnr_db=float(psnr(xb[j:j + 1].cpu(), regen[j:j + 1].cpu())[0])))
            if len(shown) < rcfg["n_examples"]:
                shown.append((xb[j].cpu(), regen[j].cpu(), rows[-1]))
    df = pd.DataFrame(rows)
    df.to_csv(path_in(cfg, "results_dir", "failure_cases.csv"), index=False)
    if not shown:
        print("no confident-but-wrong cases found")
        return
    fig, axes = plt.subplots(2, len(shown), figsize=(2.1 * len(shown), 4.8), squeeze=False)
    for c, (orig, reg, r) in enumerate(shown):
        axes[0, c].imshow(orig.permute(1, 2, 0).numpy())
        axes[0, c].set_title(f"true: {r['true']}", fontsize=8)
        axes[1, c].imshow(reg.permute(1, 2, 0).clamp(0, 1).numpy())
        axes[1, c].set_title(f"head: {r['head']} ({r['confidence']:.2f})\nregen clf: {r['regen_classifier']}", fontsize=7)
        for a in axes[:, c]:
            a.axis("off")
    fig.suptitle(f"Confident-but-wrong decisions, variable-rate model, k = {k}, {snr:g} dB "
                 f"({len(df)} of {n} test images, {100 * len(df) / n:.1f}%). Top: sent; bottom: regenerated", fontsize=9)
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", "failure_cases.png"), dpi=150)
    plt.close(fig)
    agree = df.regen_agrees_with_head.mean() if len(df) else np.nan
    print(f"wrote failure_cases.png/.csv: {len(df)} confident-but-wrong; regenerated image agrees with the wrong head "
          f"label in {100 * agree:.0f}% of them")


# ------------------------------------------------------------------ part 3
@torch.no_grad()
def ladder_tables(vr, clf, x8, y, snr_per_image, ladder, device, noise_seed, bs=500):
    """conf, correct, agree arrays (N, len(ladder)) when each image is sent at ITS OWN SNR with each k."""
    n = len(x8)
    conf, correct, agree = (np.zeros((n, len(ladder))), np.zeros((n, len(ladder)), bool),
                            np.zeros((n, len(ladder)), bool))
    with fixed_rng(noise_seed):
        for j, k in enumerate(ladder):
            for s in range(0, n, bs):
                xb = x8[s:s + bs].to(device).float() / 255.0
                snr = torch.as_tensor(snr_per_image[s:s + bs], dtype=torch.float32, device=device)
                logits, regen = proposed_pass(vr, xb, snr, k)
                c, pred = confidence_and_prediction(logits.cpu())
                conf[s:s + bs, j], correct[s:s + bs, j] = c, pred == y[s:s + bs].numpy()
                agree[s:s + bs, j] = clf(regen).argmax(1).cpu().numpy() == pred
    return conf, correct, agree


def run_policy(conf, correct, agree, ladder, tau, use_agree, start=None):
    """Fallback from column start[i] (default 0) upward.  Returns per-image final column, symbols sent, rounds, flag."""
    n, K = conf.shape
    start = np.zeros(n, int) if start is None else np.asarray(start)
    ok = conf >= tau
    if use_agree:
        ok &= agree
    ks = np.asarray(ladder, float)
    final, sent, rounds, flag = np.empty(n, int), np.zeros(n), np.zeros(n, int), np.zeros(n, bool)
    for i in range(n):
        j = start[i]
        while True:
            sent[i] += ks[j]
            if ok[i, j] or j == K - 1:
                break
            j += 1
            rounds[i] += 1
        final[i], flag[i] = j, not ok[i, j]
    return final, sent, rounds, flag


def policy_scores(name, conf, correct, agree, ladder, final, sent, rounds, flag, w, mu, k_max, start=None):
    n = len(final)
    start = np.zeros(n, int) if start is None else np.asarray(start)
    fin_ok = correct[np.arange(n), final]
    first_ok = correct[np.arange(n), start]
    acc = fin_ok.mean()
    wrong0 = ~first_ok
    return dict(policy=name, accuracy=acc, mean_symbols=sent.mean(), mean_final_k=np.asarray(ladder)[final].mean(),
                utility=w * acc - mu * sent.mean() / k_max, flagged_rate=flag.mean(),
                accuracy_unflagged=fin_ok[~flag].mean() if (~flag).any() else np.nan,
                accuracy_flagged=fin_ok[flag].mean() if flag.any() else np.nan,
                errors_caught=float(((fin_ok | flag) & wrong0).sum() / max(wrong0.sum(), 1)),
                false_alarm_rate=float(((rounds > 0) & first_ok).sum() / max(first_ok.sum(), 1)),
                mean_feedback_messages=rounds.mean(), max_rounds=int(rounds.max()))


def part_fallback(cfg, args, d, device, clf):
    _, vr = load_models(cfg, args, device, clf)
    if vr is None:
        print("SKIP fallback: no variable_rate checkpoint")
        return
    rcfg, grid = cfg["reliability"], cfg["channel"]["snr_eval_db"]
    ladder, k_max = rcfg["ladder"], cfg["variable_rate"]["k_max"]
    prof = cfg["controller"]["profiles"][rcfg["profile"]]
    w, mu, a_min = prof["w"], cfg["variable_rate"]["mu_rate"], prof["a_min"]
    rng = np.random.default_rng(rcfg["draw_seed"])
    n = args.n_test or cfg["eval"]["n_test"]
    splits = {}
    for split, x8, y in (("val", d["x_val"], d["y_val"]), ("test", d["x_test"][:n], d["y_test"][:n])):
        snr = rng.choice(grid, size=len(x8))
        splits[split] = (snr, *ladder_tables(vr, clf, x8, y, snr, ladder, device, rcfg["noise_seed"]))
        print(f"fallback tables: {split} done", flush=True)

    # rule-based controller (open loop), from the validation accuracy per (k, SNR)
    vsnr, vconf, vcorrect, vagree = splits["val"]
    val_acc = np.array([[vcorrect[vsnr == g, j].mean() for g in grid] for j in range(len(ladder))])
    rule_col, _ = rule_based_choice(val_acc, ladder, w, a_min, mu, k_max, cfg["controller"]["k_cap"])
    rule_start = lambda snr: rule_col[np.searchsorted(grid, snr)]

    sweep = []
    for use_agree in (False, True):
        for tau in rcfg["tau_grid"]:
            for start_name in ("smallest", "rule"):
                st = None if start_name == "smallest" else rule_start(vsnr)
                res = run_policy(vconf, vcorrect, vagree, ladder, tau, use_agree, st)
                sweep.append(dict(variant="agreement" if use_agree else "confidence", start=start_name, tau=tau,
                                  **policy_scores("", vconf, vcorrect, vagree, ladder, *res, w, mu, k_max, st)))
    sw = pd.DataFrame(sweep).drop(columns="policy")
    sw.to_csv(path_in(cfg, "results_dir", "fallback_val_sweep.csv"), index=False)

    tsnr, tconf, tcorrect, tagree = splits["test"]
    rows, n_t = [], len(tsnr)
    for j, k in enumerate(ladder):
        col = np.full(n_t, j)
        rows.append(policy_scores(f"fixed_k{k}", tconf, tcorrect, tagree, ladder, col, np.full(n_t, float(k)),
                                  np.zeros(n_t, int), np.zeros(n_t, bool), w, mu, k_max, col))
    rc = rule_start(tsnr)
    rows.append(policy_scores("rule_based", tconf, tcorrect, tagree, ladder, rc, np.asarray(ladder, float)[rc],
                              np.zeros(n_t, int), np.zeros(n_t, bool), w, mu, k_max, rc))
    for (variant, start_name), grp in sw.groupby(["variant", "start"]):
        best = grp.loc[grp.utility.idxmax()]
        st = None if start_name == "smallest" else rc
        res = run_policy(tconf, tcorrect, tagree, ladder, best.tau, variant == "agreement", st)
        rows.append(dict(**policy_scores(f"fallback_{variant}_from_{start_name}", tconf, tcorrect, tagree, ladder,
                                         *res, w, mu, k_max, st), tau=best.tau))
    test = pd.DataFrame(rows)
    test["profile"], test["w"], test["mu"] = rcfg["profile"], w, mu
    rx = vr.rx
    test["decoder_macs_per_check"] = count_macs(rx.dec, torch.zeros(1, rx.mu.out_features + 1, device=next(rx.parameters()).device))
    test.to_csv(path_in(cfg, "results_dir", "fallback_test.csv"), index=False)

    # figure: test accuracy vs mean symbols for every threshold (shown for transparency; tau is chosen on validation)
    fig, ax = plt.subplots(figsize=(7, 5))
    for use_agree, start_name, mk in ((False, "smallest", "o-"), (True, "smallest", "s-"), (False, "rule", "^-")):
        pts = []
        for tau in rcfg["tau_grid"]:
            st = None if start_name == "smallest" else rc
            res = run_policy(tconf, tcorrect, tagree, ladder, tau, use_agree, st)
            pts.append((res[1].mean(), tcorrect[np.arange(n_t), res[0]].mean()))
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], mk, ms=4, label=f"fallback, {'agreement' if use_agree else 'confidence'}, "
                                                       f"start {start_name} (one point per tau)")
    fx = test[test.policy.str.startswith("fixed")]
    ax.plot(fx.mean_symbols, fx.accuracy, "kD--", ms=5, label="fixed k")
    rb = test[test.policy == "rule_based"]
    ax.plot(rb.mean_symbols, rb.accuracy, "r*", ms=12, label="rule-based controller")
    ch = test[test.policy.str.startswith("fallback")]
    ax.scatter(ch.mean_symbols, ch.accuracy, s=120, facecolors="none", edgecolors="m", label="tau chosen on validation")
    ax.set_xlabel("mean symbols sent per image (resends counted in full)")
    ax.set_ylabel("test accuracy")
    ax.set_title(f"Fallback vs open-loop policies (profile {rcfg['profile']})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path_in(cfg, "results_dir", "fallback_tradeoff.png"), dpi=150)
    plt.close(fig)
    print("wrote fallback_val_sweep.csv, fallback_test.csv, fallback_tradeoff.png")
    print(test[["policy", "accuracy", "mean_symbols", "utility", "flagged_rate", "errors_caught",
                "false_alarm_rate"]].to_string(index=False))


def main():
    p = base_parser("tasks B4/B6: reliability metrics, failure cases, fallback")
    p.add_argument("--part", choices=("metrics", "failures", "fallback", "all"), default="all")
    p.add_argument("--n_test", type=int, default=None, help="use only the first N test images (quick check)")
    add_run_args(p)
    add_classifier_args(p)
    args = p.parse_args()
    cfg = load_config(args.config)
    device = get_device()
    set_seed(cfg["seed"])
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    clf = load_classifier(require_checkpoint(cfg, "classifier", args.clf_tag, pick_seed(cfg, args.clf_seed)), device)
    if args.part in ("metrics", "all"):
        part_metrics(cfg, args, d, device, clf)
    if args.part in ("failures", "all"):
        part_failures(cfg, args, d, device, clf)
    if args.part in ("fallback", "all"):
        part_fallback(cfg, args, d, device, clf)


if __name__ == "__main__":
    main()
