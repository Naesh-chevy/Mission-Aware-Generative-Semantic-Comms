"""ONE evaluation script for every method.  Writes results/results.csv (one row per method x SNR).

--tag / --seed choose which trained autoencoder and proposed models are loaded; --clf-tag / --clf-seed choose the
frozen task classifier (see semcom/runs.py).  If any of them differs from the default, the output file is named
after the selection, so results.csv is not overwritten.  The test noise is the same for every training seed.

For each method and each SNR in config channel.snr_eval_db it measures on the CIFAR-10 TEST set:
    accuracy            fraction of test images classified correctly after the full tx -> channel -> rx chain
    acc_stderr          binomial standard error sqrt(p(1-p)/n)  (test-set sampling only; one training seed)
    symbols_per_sample  real channel uses actually sent per image (mean)
    bandwidth_ratio     symbols_per_sample / 3072  (source = 3*32*32 real samples)
    decode_fail_rate    (JPEG only) fraction of images whose bitstream could not be decoded
and, once per method (independent of SNR):
    latency_ms_median   wall-clock of the whole pipeline for ONE image (batch size 1), incl. channel simulation
    macs_tx, macs_rx    multiply-accumulates per image at transmitter / receiver (energy proxy)

Channel noise is seeded per (method, SNR) so reruns on the same device give identical numbers.
Methods whose checkpoint is missing are skipped with a message (the classifier is required).  For a non-default
--tag / --seed, finding no learned model at all is an error.
"""
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch

from semcom.data import batches, load_cifar10
from semcom.methods import (AutoencoderMethod, CleanReference, JPEGMethod, ProposedMethod, VariableRateMethod,
                            load_autoencoder, load_classifier, load_proposed, load_variable_rate)
from semcom.runs import (BASE_TAG, add_classifier_args, add_run_args, find_checkpoint, pick_seed,
                         require_checkpoint, run_name)
from semcom.utils import base_parser, get_device, load_config, path_in, set_seed


def build_methods(cfg, device, tag, seed, clf_tag, clf_seed):
    """Returns the methods and, for each, which run it is (columns added to the CSV for traceability)."""
    clf_path = require_checkpoint(cfg, "classifier", clf_tag, clf_seed)
    clf = load_classifier(clf_path, device)
    clf_file = os.path.basename(clf_path)
    methods = [CleanReference(clf, device)]
    methods += [JPEGMethod(q, clf, device) for q in cfg["jpeg"]["qualities"]]
    runs = {m.name: dict(tag="", train_seed="", checkpoint="", classifier=clf_file) for m in methods}

    def learned(model, make, uses_classifier):
        path = find_checkpoint(cfg, model, tag, seed)
        if path is None:
            print(f"SKIP {model}: no checkpoint {run_name(model, tag, seed)}.pt")
            return
        m = make(path)
        methods.append(m)
        runs[m.name] = dict(tag=tag, train_seed=seed, checkpoint=os.path.basename(path),
                            classifier=clf_file if uses_classifier else "")

    for k in cfg["autoencoder"]["k_list"]:
        learned(f"ae_k{k}", lambda path: AutoencoderMethod(k, load_autoencoder(path, device), clf, device), True)
    for k in cfg["proposed"]["k_list"]:
        learned(f"proposed_k{k}", lambda path: ProposedMethod(k, load_proposed(path, device), device), False)
    if "variable_rate" in cfg:                         # ONE checkpoint gives one method per k in k_list
        path = find_checkpoint(cfg, "variable_rate", tag, seed)
        if path is None:
            print(f"SKIP variable_rate: no checkpoint {run_name('variable_rate', tag, seed)}.pt")
        else:
            system = load_variable_rate(path, device)
            for k in cfg["variable_rate"]["k_list"]:
                m = VariableRateMethod(k, system, device)
                methods.append(m)
                runs[m.name] = dict(tag=tag, train_seed=seed, checkpoint=os.path.basename(path), classifier="")
    return methods, runs


def output_names(cfg, out, tag, seed, clf_tag, clf_seed):
    """(results csv name, run info name).  Only the default selection writes results.csv by default."""
    if out is None:
        parts = ["results"]
        if (tag, seed) != (BASE_TAG, cfg["seed"]):
            parts.append(f"{tag}_seed{seed}")
        if (clf_tag, clf_seed) != (BASE_TAG, cfg["seed"]):
            parts.append(f"clf-{clf_tag}_seed{clf_seed}")
        out = "_".join(parts) + ".csv"
    info = "run_info.json" if out == "results.csv" else os.path.splitext(out)[0] + "_run_info.json"
    return out, info


def measure_latency(method, x, n, snr_db=10.0):
    """Median wall-clock ms to push ONE image through the whole chain (after warm-up)."""
    for i in range(10):                                   # warm-up (allocator, caches, first-call overheads)
        method.predict(x[i:i + 1], snr_db)
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        method.predict(x[i:i + 1], snr_db)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def eval_point(method, xt, yt, snr_db, seed, bs, source_size):
    """Accuracy and bandwidth of `method` at one SNR on the whole (x_test, y_test)."""
    torch.manual_seed(seed)
    if hasattr(method, "decode_failures"):
        method.decode_failures, method.images_sent = 0, 0
    correct, syms = 0, []
    for xb, yb in batches(xt, yt, bs, "cpu"):
        logits, n_sym = method.predict(xb, snr_db)
        correct += (logits.argmax(1) == yb).sum().item()
        syms.append(n_sym)
    n = len(xt)
    acc = correct / n
    sym = float(np.mean(np.concatenate(syms)))
    fail = method.decode_failures / max(method.images_sent, 1) if hasattr(method, "decode_failures") else np.nan
    return dict(accuracy=acc, acc_stderr=float(np.sqrt(acc * (1 - acc) / n)), symbols_per_sample=sym,
                bandwidth_ratio=sym / source_size, decode_fail_rate=fail)


def main():
    p = base_parser("evaluate all methods")
    p.add_argument("--n_test", type=int, default=None, help="use only the first N test images (quick check)")
    p.add_argument("--out", default=None, help="output csv name inside results/ (default: results.csv, or a name "
                                               "built from the tag and seed options when they are not the default)")
    add_run_args(p)
    add_classifier_args(p)
    args = p.parse_args()
    cfg = load_config(args.config)
    e = cfg["eval"]
    device = get_device()
    set_seed(cfg["seed"])
    d = load_cifar10(path_in(cfg, "data_dir"), cfg["data"]["val_size"], cfg["seed"])
    n = args.n_test or e["n_test"]
    xt, yt = d["x_test"][:n], d["y_test"][:n]
    seed, clf_seed = pick_seed(cfg, args.seed), pick_seed(cfg, args.clf_seed)
    methods, runs = build_methods(cfg, device, args.tag, seed, args.clf_tag, clf_seed)
    if (args.tag, seed) != (BASE_TAG, cfg["seed"]) and not any(r["tag"] for r in runs.values()):
        raise SystemExit(f"no learned model found for tag '{args.tag}', seed {seed}")
    out_name, info_name = output_names(cfg, args.out, args.tag, seed, args.clf_tag, clf_seed)
    rows = []
    for m in methods:
        t0 = time.time()
        macs = m.macs()
        lat = measure_latency(m, xt.float() / 255.0, e["latency_samples"])
        snrs = [np.nan] if m.family == "reference" else cfg["channel"]["snr_eval_db"]
        for i, snr in enumerate(snrs):
            r = eval_point(m, xt, yt, 0.0 if np.isnan(snr) else snr, cfg["seed"] * 1000 + i, e["batch_size"], cfg["source_size"])
            rows.append(dict(method=m.name, family=m.family, setting=m.setting, snr_db=snr, n_test=n, **r,
                             latency_ms_median=lat, macs_tx=macs["tx"], macs_rx=macs["rx"],
                             macs_total=float(np.nansum([macs["tx"], macs["rx"]])), macs_note=macs["note"],
                             device=str(device), **runs[m.name]))
        print(f"{m.name:16s} done in {time.time() - t0:5.0f}s  (latency {lat:.2f} ms/sample)", flush=True)
    df = pd.DataFrame(rows)
    out = path_in(cfg, "results_dir", out_name)
    df.to_csv(out, index=False)
    with open(path_in(cfg, "results_dir", info_name), "w") as f:
        json.dump(dict(device=str(device), torch=torch.__version__, torch_threads=torch.get_num_threads(),
                       python=platform.python_version(), platform=platform.platform(), n_test=n,
                       seed=cfg["seed"], tag=args.tag, train_seed=seed, clf_tag=args.clf_tag, clf_seed=clf_seed),
                  f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
