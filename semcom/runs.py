"""Run naming, checkpoint lookup and per-epoch training history.  Shared by the training scripts and evaluate.py.

A trained model is identified by (model, tag, seed):
    model  classifier | ae_k{k} | proposed_k{k}
    tag    which variant it is.  "base" = the settings in config.yaml; use another tag for an ablation or a sweep
    seed   TRAINING seed: weight initialisation, batch order, augmentation and training noise.
           It does not change the train/validation split, which always uses `seed` from the config file.

    checkpoints/{model}_{tag}_seed{seed}.pt
    results/history/{model}_{tag}_seed{seed}.csv        one row per epoch

History columns: train_<x> is the mean over the epoch's training batches (augmented images, weights still changing);
val_<x> is measured after the epoch on the clean validation images.  So train and validation loss are not measured
under identical conditions.  <x> is a raw loss term, w_<x> is that term times its weight, and the w_ terms of one
split add up to its `loss`.
"""
import argparse
import contextlib
import csv
import os
import re

import torch

from semcom.utils import path_in

BASE_TAG = "base"
VAL_NOISE_SEED = 12345      # validation loss sees the same channel noise and SNRs at every epoch and in every run


# ------------------------------------------------------------------ command-line options
def _tag(text):
    if not re.fullmatch(r"[A-Za-z0-9-]+", text):
        raise argparse.ArgumentTypeError("a tag may contain only letters, digits and hyphens")
    return text


def add_run_args(parser):
    """--tag and --seed: which trained model to write (training) or load (evaluation)."""
    parser.add_argument("--tag", type=_tag, default=BASE_TAG, help="variant name used in file names (default: base)")
    parser.add_argument("--seed", type=int, default=None, help="training seed (default: seed in the config file)")


def add_classifier_args(parser):
    """--clf-tag and --clf-seed: which frozen task classifier to use.  Independent of --tag / --seed."""
    parser.add_argument("--clf-tag", type=_tag, default=BASE_TAG, help="tag of the task classifier (default: base)")
    parser.add_argument("--clf-seed", type=int, default=None, help="seed of the task classifier (default: config seed)")


def pick_seed(cfg, seed):
    return cfg["seed"] if seed is None else seed


# ------------------------------------------------------------------ file names
def run_name(model, tag, seed):
    return f"{model}_{tag}_seed{seed}"


def checkpoint_path(cfg, model, tag, seed):
    """Where a training script saves this run."""
    return path_in(cfg, "ckpt_dir", run_name(model, tag, seed) + ".pt")


def find_checkpoint(cfg, model, tag, seed):
    """Path of the checkpoint to load, or None.

    The midway checkpoints were saved as {model}.pt.  They count as tag "base" with the config seed, and are used
    only if no file with the new name exists.  A message says so, so an old model is never loaded silently.
    """
    path = checkpoint_path(cfg, model, tag, seed)
    if os.path.exists(path):
        return path
    legacy = path_in(cfg, "ckpt_dir", model + ".pt")
    if tag == BASE_TAG and seed == cfg["seed"] and os.path.exists(legacy):
        print(f"note: loading midway checkpoint {model}.pt as {run_name(model, tag, seed)}")
        return legacy
    return None


def require_checkpoint(cfg, model, tag, seed):
    path = find_checkpoint(cfg, model, tag, seed)
    if path is None:
        raise SystemExit(f"missing checkpoint {checkpoint_path(cfg, model, tag, seed)}\n"
                         f"train it first, or choose another one (for the classifier: --clf-tag / --clf-seed)")
    return path


# ------------------------------------------------------------------ training history
class History:
    """Per-epoch CSV.  Rewritten after every epoch, so an interrupted run keeps the epochs it finished
    (compare the number of rows with the `epochs` column to spot one)."""

    def __init__(self, cfg, model, tag, seed, epochs, params, **settings):
        self.path = os.path.join(path_in(cfg, "results_dir"), "history", run_name(model, tag, seed) + ".csv")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.constant = dict(model=model, tag=tag, seed=seed, epochs=epochs, params=params, **settings)
        self.rows = []

    def add(self, epoch, **metrics):
        self.rows.append({**self.constant, "epoch": epoch, **metrics})
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)


@contextlib.contextmanager
def fixed_rng(seed=VAL_NOISE_SEED):
    """Run a block with its own fixed random numbers and then restore the random state, so that computing a
    validation loss does not change anything that happens in training afterwards."""
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(seed)
        yield
