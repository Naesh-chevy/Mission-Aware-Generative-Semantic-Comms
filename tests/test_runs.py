"""Run naming, checkpoint lookup, history files and the logged loss terms."""
import argparse
import csv

import pytest
import torch

from evaluate import output_names
from semcom.models import ProposedSystem
from semcom.runs import History, add_run_args, checkpoint_path, find_checkpoint, fixed_rng, run_name
from train_proposed import proposed_loss


@pytest.fixture
def cfg(tmp_path):
    """A config whose checkpoint and results folders are temporary (the project folders are never touched)."""
    return {"seed": 0, "paths": {"ckpt_dir": str(tmp_path / "ckpt"), "results_dir": str(tmp_path / "results")}}


def test_seeds_and_tags_get_different_files(cfg):
    names = {run_name(m, t, s) for m in ("ae_k16", "proposed_k16") for t in ("base", "norec") for s in (0, 1)}
    assert len(names) == 8
    assert checkpoint_path(cfg, "ae_k16", "base", 0).endswith("ae_k16_base_seed0.pt")


@pytest.mark.parametrize("bad", ["a_b", "../x", "a b", ""])
def test_bad_tags_are_rejected(bad, capsys):
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--tag", bad])


def test_midway_checkpoint_only_stands_in_for_base_config_seed(cfg):
    assert find_checkpoint(cfg, "ae_k16", "base", 0) is None
    new = checkpoint_path(cfg, "ae_k16", "base", 0)                  # also creates the folder
    legacy = new.replace("ae_k16_base_seed0.pt", "ae_k16.pt")
    open(legacy, "wb").close()
    assert find_checkpoint(cfg, "ae_k16", "base", 0) == legacy
    assert find_checkpoint(cfg, "ae_k16", "base", 1) is None         # another seed must not silently reuse it
    assert find_checkpoint(cfg, "ae_k16", "norec", 0) is None        # neither may another variant
    open(new, "wb").close()
    assert find_checkpoint(cfg, "ae_k16", "base", 0) == new          # a retrained model wins over the midway one


def test_history_has_one_row_per_epoch(cfg):
    h = History(cfg, "ae_k16", "base", 1, 3, 100, lr=0.001)
    h.add(1, train_loss=0.5, val_loss=0.6)
    h.add(2, train_loss=0.4, val_loss=0.5)
    with open(h.path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert h.path.endswith("ae_k16_base_seed1.csv")
    assert [r["epoch"] for r in rows] == ["1", "2"]
    assert rows[1]["val_loss"] == "0.5" and rows[1]["seed"] == "1" and rows[1]["epochs"] == "3"


def test_fixed_rng_repeats_itself_and_leaves_training_stream_alone():
    torch.manual_seed(7)
    expected = torch.randn(5)
    torch.manual_seed(7)
    with fixed_rng():
        a = torch.randn(5)
    after = torch.randn(5)
    with fixed_rng():
        b = torch.randn(5)
    assert torch.equal(after, expected)
    assert torch.equal(a, b)


def test_weighted_loss_terms_add_up_to_the_loss():
    torch.manual_seed(0)
    p = dict(lambda_rec=10.0, beta_kl=0.01, mu_rate=0.1, k_max=256)
    x, y = torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 2, 3])
    loss, parts = proposed_loss(ProposedSystem(16, 8)(x, 10.0), x, y, 16, p)
    assert sum(v for key, v in parts.items() if key.startswith("w_")) == pytest.approx(loss.item(), rel=1e-5)
    assert parts["rate"] == pytest.approx(16 / 256)
    assert parts["w_rate"] == pytest.approx(0.1 * 16 / 256)


def test_only_the_default_selection_writes_results_csv(cfg):
    assert output_names(cfg, None, "base", 0, "base", 0) == ("results.csv", "run_info.json")
    assert output_names(cfg, None, "base", 1, "base", 0) == ("results_base_seed1.csv", "results_base_seed1_run_info.json")
    assert output_names(cfg, None, "norec", 0, "base", 0)[0] == "results_norec_seed0.csv"
    assert output_names(cfg, None, "base", 0, "ft", 0)[0] == "results_clf-ft_seed0.csv"
    assert output_names(cfg, "quick.csv", "base", 0, "base", 0) == ("quick.csv", "quick_run_info.json")
