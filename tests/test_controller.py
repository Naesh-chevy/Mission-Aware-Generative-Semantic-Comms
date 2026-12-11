"""Tests for the rule-based rate controller (semcom/controller.py).  Small hand-made tables, no trained model."""
import numpy as np
import pytest
import torch

from semcom.controller import (LearnedController, correctness_matrix, policy_columns, rule_based_choice, score,
                               train_controller, utility, validation_tables)

KS = [16, 64, 256]
MU, K_MAX = 0.1, 256


def test_utility_formula():
    # 3 * 0.8 - 0.1 * 128 / 256 = 2.4 - 0.05
    assert utility(0.8, 128, 3.0, MU, K_MAX) == pytest.approx(2.35)


def test_rule_picks_highest_utility_among_feasible():
    # one SNR column; accuracy grows with k.  w = 10 makes the extra accuracy worth the extra symbols.
    acc = np.array([[0.50], [0.70], [0.75]])
    col, outage = rule_based_choice(acc, KS, w=10.0, a_min=0.0, mu=MU, k_max=K_MAX, k_cap=256)
    # U = 10*acc - 0.1*k/256: k16 -> 4.994, k64 -> 6.975, k256 -> 7.4  -> k256
    assert KS[col[0]] == 256 and not outage[0]
    # with w = 1 the rate cost dominates: U = acc - 0.1*k/256 -> k16 0.494, k64 0.675, k256 0.65 -> k64
    col, _ = rule_based_choice(acc, KS, w=1.0, a_min=0.0, mu=MU, k_max=K_MAX, k_cap=256)
    assert KS[col[0]] == 64


def test_rule_respects_the_accuracy_floor():
    acc = np.array([[0.50], [0.70], [0.75]])
    col, outage = rule_based_choice(acc, KS, w=1.0, a_min=0.72, mu=MU, k_max=K_MAX, k_cap=256)
    assert KS[col[0]] == 256 and not outage[0]        # k64 would have the best utility but is below the floor


def test_rule_respects_k_cap():
    acc = np.array([[0.50], [0.70], [0.75]])
    col, outage = rule_based_choice(acc, KS, w=10.0, a_min=0.0, mu=MU, k_max=K_MAX, k_cap=64)
    assert KS[col[0]] == 64 and not outage[0]
    with pytest.raises(ValueError):
        rule_based_choice(acc, KS, w=1.0, a_min=0.0, mu=MU, k_max=K_MAX, k_cap=8)


def test_outage_is_flagged_and_sends_best_effort_within_cap():
    acc = np.array([[0.30, 0.50], [0.40, 0.80], [0.45, 0.85]])      # two SNRs; at the first nothing reaches 0.6
    col, outage = rule_based_choice(acc, KS, w=3.0, a_min=0.6, mu=MU, k_max=K_MAX, k_cap=256)
    assert list(outage) == [True, False]
    assert KS[col[0]] == 256                                  # best accuracy among allowed k
    col, outage = rule_based_choice(acc, KS, w=3.0, a_min=0.6, mu=MU, k_max=K_MAX, k_cap=64)
    assert outage[0] and KS[col[0]] == 64                      # best accuracy among k <= cap


def test_tie_goes_to_the_smaller_k():
    # w = 1, mu = 0.5: U(k16) = 0.5 - 0.03125 and U(k64) = 0.59375 - 0.125 are both 0.46875 (exact in binary)
    acc = np.array([[0.5], [0.59375], [0.0]])
    col, _ = rule_based_choice(acc, KS, w=1.0, a_min=0.0, mu=0.5, k_max=K_MAX, k_cap=256)
    assert KS[col[0]] == 16


def test_fixed_random_and_rule_policies():
    snr_idx = np.array([0, 1, 1, 0])
    correct = np.ones((4, 3), bool)
    assert list(policy_columns("fixed_smallest", snr_idx, correct, KS)) == [0] * 4
    assert list(policy_columns("fixed_largest", snr_idx, correct, KS)) == [2] * 4
    assert list(policy_columns("fixed_largest", snr_idx, correct, KS, k_cap=64)) == [1] * 4
    rule = (np.array([2, 1]), np.array([False, False]))
    assert list(policy_columns("rule_based", snr_idx, correct, KS, choice=rule)) == [2, 1, 1, 2]
    r = policy_columns("random", np.zeros(300, int), correct[:1].repeat(300, 0), KS, rng=np.random.default_rng(0), k_cap=64)
    assert set(r) == {0, 1}                                   # only k16 and k64 are allowed under the cap


def test_oracle_takes_the_smallest_correct_k_or_the_smallest_if_none():
    correct = np.array([[True, True, True],      # right already at k16
                        [False, True, True],     # needs k64
                        [False, False, True],    # needs k256
                        [False, False, False]])  # never right: no point sending more
    cols = policy_columns("oracle", np.zeros(4, int), correct, KS)
    assert list(cols) == [0, 1, 2, 0]


def test_score_numbers():
    correct = np.array([[True, True, True], [False, True, True], [False, False, False], [False, False, True]])
    cols = np.array([0, 1, 1, 2])                    # k = 16, 64, 64, 256 ; right = T, T, F, T
    val_acc = np.array([[0.3, 0.9], [0.5, 0.9], [0.8, 0.9]])      # (k, snr)
    s = score(cols, np.array([0, 0, 0, 1]), correct, KS, val_acc, w=2.0, a_min=0.4, mu=MU, k_max=K_MAX)
    assert s["accuracy"] == pytest.approx(0.75)
    assert s["mean_symbols"] == pytest.approx((16 + 64 + 64 + 256) / 4)
    # utility per image: 2*right - 0.1*k/256
    assert s["utility"] == pytest.approx(np.mean([2 - 0.1 * 16 / 256, 2 - 0.1 * 64 / 256, 0 - 0.1 * 64 / 256, 2 - 0.1]))
    # outage: val_acc[col, snr] = 0.3 (<0.4), 0.5, 0.5, 0.9 -> 1 of 4
    assert s["outage_rate"] == pytest.approx(0.25)
    assert np.isnan(score(cols, np.array([0, 0, 0, 1]), correct, KS, val_acc, 2.0, 0.4, MU, K_MAX, with_outage=False)["outage_rate"])


class FakeSystem:
    """predict_logits answers with class (image id + k + snr) % 3, so every (image, snr, k) result is known."""

    def eval(self):
        return self

    def predict_logits(self, x, snr_db, k):
        image_id = (x[:, 0, 0, 0] * 255).round().long()
        pred = (image_id + k + int(snr_db)) % 3
        return torch.nn.functional.one_hot(pred, 3).float()


def test_correctness_matrix_uses_each_images_own_snr_and_k():
    n = 12
    x = torch.arange(n, dtype=torch.uint8).view(n, 1, 1, 1).repeat(1, 3, 32, 32)   # pixel value = image id
    y = torch.arange(n) % 3
    snr = np.array([0, 5] * (n // 2))
    got = correctness_matrix(FakeSystem(), x, y, snr, KS, "cpu", noise_seed=1, batch_size=4)
    want = np.array([[(i + k + int(snr[i])) % 3 == int(y[i]) for k in KS] for i in range(n)])
    assert got.shape == (n, 3) and (got == want).all()


# ------------------------------------------------------------------ learned controller
GRID = [0.0, 10.0]


def train(ce, acc, mu=MU, k_cap=256, rho=10.0, steps=600, w_range=(1.0, 10.0), a_range=(0.4, 0.7)):
    return train_controller(np.asarray(ce, float), np.asarray(acc, float), KS, GRID, w_range, a_range, mu, K_MAX, k_cap,
                            rho=rho, hidden=16, steps=steps, batch=64, lr=0.02, seed=0, log_every=100)


def test_learned_probabilities_sum_to_one_and_respect_the_cap():
    ctrl = LearnedController(KS, hidden=8)
    p = ctrl.probs(torch.tensor([0.0, 10.0]), torch.tensor([1.0, 5.0]), torch.tensor([0.4, 0.6]), k_cap=64)
    assert torch.allclose(p.sum(-1), torch.ones(2))
    assert (p[:, 2] == 0).all()                      # k = 256 is above the cap: probability exactly 0


def test_rate_term_gives_the_controller_a_gradient():
    """Equal task loss and accuracy at every k: only the rate term tells k apart, and it must pull towards k16."""
    ce = np.full((3, 2), 1.0)
    acc = np.full((3, 2), 0.9)
    ctrl, hist = train(ce, acc, mu=0.5)
    col, _ = ctrl.choose(GRID, 3.0, 0.5, 256, acc)
    assert list(col) == [0, 0]
    assert hist[-1]["mean_symbols"] < hist[0]["mean_symbols"]
    # without the rate term nothing separates the k values, so nothing is learned about k: the mean stays near uniform
    _, flat = train(ce, acc, mu=0.0)
    assert abs(flat[-1]["mean_symbols"] - np.mean(KS)) < 40


def test_learned_finds_the_k_with_the_lowest_cost():
    # cross-entropy falls steeply up to k64 and then barely moves; accuracy follows
    ce = np.array([[1.5, 1.5], [1.0, 1.0], [0.99, 0.99]])
    acc = np.array([[0.5, 0.5], [0.8, 0.8], [0.81, 0.81]])
    ctrl, _ = train(ce, acc, a_range=(0.4, 0.4))
    col, outage = ctrl.choose(GRID, 3.0, 0.4, 256, acc)
    assert [KS[i] for i in col] == [64, 64] and not outage.any()


def test_learned_respects_cap_and_flags_outage():
    ce = np.array([[1.5, 1.5], [1.0, 1.0], [0.99, 0.99]])
    acc = np.array([[0.5, 0.5], [0.8, 0.8], [0.81, 0.81]])
    ctrl, _ = train(ce, acc, k_cap=16)
    col, outage = ctrl.choose(GRID, 3.0, 0.7, 16, acc)
    assert list(col) == [0, 0] and outage.all()       # only k16 allowed, and 0.5 < 0.7


def test_validation_tables_match_correctness_matrix_and_give_cross_entropy():
    n = 12
    x = torch.arange(n, dtype=torch.uint8).view(n, 1, 1, 1).repeat(1, 3, 32, 32)
    y = torch.arange(n) % 3
    acc, ce = validation_tables(FakeSystem(), x, y, [0.0, 5.0], KS, "cpu", noise_seed=1, batch_size=5)
    want = np.array([[np.mean([(i + k + int(g)) % 3 == int(y[i]) for i in range(n)]) for g in [0.0, 5.0]] for k in KS])
    assert acc.shape == ce.shape == (3, 2) and np.allclose(acc, want)
    assert (ce >= 0).all()
