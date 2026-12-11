"""Rate controller (task A4): decide HOW MANY numbers k to send for an image, given the SNR and the mission priority.

Rule-based version.  Everything the controller knows comes from the VALIDATION split:

    A(k, g)        validation accuracy of the variable-rate model when k numbers are sent at SNR g  (a lookup table)
    U(k | g, p)  = w_p * A(k, g) - mu * k / k_max                       utility of sending k numbers
    constraints    k <= k_cap                 (bandwidth / latency limit)
                   A(k, g) >= A_min(p)        (task-quality requirement)

For each SNR g and priority p the controller picks the feasible k with the highest utility (ties: the smaller k).
If NO k meets both constraints that case is an OUTAGE.  It is counted and reported.  The controller then still sends
the k (within k_cap) with the best validation accuracy, so the image gets a best effort, but it is flagged.

The controller is told the exact SNR (same assumption as the receivers).  The test set is only used to score it.

The mission priority p is a pair (w_p, A_min(p)) from config.yaml: a more critical mission values accuracy more
(bigger w_p, so it is willing to spend more symbols) and demands a higher minimum accuracy.

Learned version (LearnedController, train_controller): a small network pi(k | g, p) that outputs a probability for
each k.  It is trained, with the receiver frozen, to minimise the expected cost

    sum_k pi(k | g, p) * [ w_p * L_task(k, g) + mu * k / k_max + rho * max(0, A_min(p) - A(k, g)) ]

where L_task(k, g) is the validation cross-entropy of the variable-rate model.  The middle term is the rate term:
because pi(k) depends on the controller's weights, it now has a real gradient (with a fixed or random k it has none).
The last term softly penalises k whose validation accuracy is below the floor; rho is an assumed weight.  The bandwidth
cap is hard: k above k_cap get probability 0.  At test time the controller sends the k with the highest probability.
Since pi depends only on (g, p), it can do no better than a table lookup, so the question it answers is whether
learning the choice by gradient (with a smooth cross-entropy cost) matches the hand-made rule.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from semcom.data import batches
from semcom.runs import fixed_rng


# ------------------------------------------------------------------ measuring: which images are right at which k
@torch.no_grad()
def correctness_matrix(system, x, y, snr_db, ks, device, noise_seed, batch_size=500):
    """(N, len(ks)) bool array: is image i classified correctly when k numbers are sent at ITS OWN SNR snr_db[i]?

    One noise draw per (image, k).  The draws are fixed by `noise_seed`, so every policy that reads this matrix sees
    exactly the same channel noise.  That is what makes the policies comparable.
    """
    system.eval()
    snr_db = np.asarray(snr_db, dtype=float)
    ok = np.zeros((len(x), len(ks)), dtype=bool)
    with fixed_rng(noise_seed):
        for g in np.unique(snr_db):
            rows = np.nonzero(snr_db == g)[0]
            xg, yg = x[torch.from_numpy(rows)], y[torch.from_numpy(rows)]
            for j, k in enumerate(ks):
                start = 0
                for xb, yb in batches(xg, yg, batch_size, device):
                    pred = system.predict_logits(xb, float(g), k).argmax(1)
                    ok[rows[start:start + len(xb)], j] = (pred == yb).cpu().numpy()
                    start += len(xb)
    return ok


@torch.no_grad()
def validation_tables(system, x, y, snr_grid, ks, device, noise_seed, batch_size=500):
    """Two tables of shape (len(ks), len(snr_grid)), when EVERY image is sent at SNR g with k numbers:
    A(k, g) the accuracy and L(k, g) the mean cross-entropy (the task loss)."""
    system.eval()
    acc, ce = np.zeros((len(ks), len(snr_grid))), np.zeros((len(ks), len(snr_grid)))
    for i, g in enumerate(snr_grid):
        with fixed_rng(noise_seed):                                  # the same noise at every SNR, in every run
            for j, k in enumerate(ks):
                right = loss = 0.0
                for xb, yb in batches(x, y, batch_size, device):
                    logits = system.predict_logits(xb, float(g), k)
                    right += (logits.argmax(1) == yb).sum().item()
                    loss += F.cross_entropy(logits, yb, reduction="sum").item()
                acc[j, i], ce[j, i] = right / len(x), loss / len(x)
    return acc, ce


# ------------------------------------------------------------------ the decision rule
def utility(acc, k, w, mu, k_max):
    """U = w * accuracy - mu * k / k_max   (works on numbers and on numpy arrays)."""
    return w * np.asarray(acc) - mu * np.asarray(k) / k_max


def rule_based_choice(acc_table, ks, w, a_min, mu, k_max, k_cap):
    """Lookup table of the rule-based controller for one priority.

    acc_table  A(k, g), shape (len(ks), n_snr).  Returns (col, outage), each of length n_snr:
    col[g] = index into `ks` of the chosen k, outage[g] = True when no allowed k reaches a_min at that SNR.
    """
    ks = np.asarray(ks)
    allowed = ks <= k_cap
    if not allowed.any():
        raise ValueError(f"k_cap = {k_cap} is below the smallest k ({ks.min()})")
    col, outage = np.zeros(acc_table.shape[1], dtype=int), np.zeros(acc_table.shape[1], dtype=bool)
    for g in range(acc_table.shape[1]):
        acc = acc_table[:, g]
        feasible = allowed & (acc >= a_min)
        if feasible.any():
            u = np.where(feasible, utility(acc, ks, w, mu, k_max), -np.inf)
            col[g] = int(np.argmax(u))                       # argmax returns the first (smallest k) on a tie
        else:
            outage[g] = True
            col[g] = int(np.argmax(np.where(allowed, acc, -np.inf)))     # best effort, flagged as outage
    return col, outage


# ------------------------------------------------------------------ the learned controller
class LearnedController(nn.Module):
    """pi(k | g, p): a small network from (SNR, w, A_min) to a probability for every k in `ks`."""

    def __init__(self, ks, hidden=32):
        super().__init__()
        self.register_buffer("ks", torch.tensor(ks, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, len(ks)))

    def logits(self, snr_db, w, a_min, k_cap):
        """Scores for every k; k above the bandwidth cap get -inf, so their probability is exactly 0."""
        feats = torch.stack([snr_db / 20.0, torch.log10(w), a_min], dim=-1)       # rough scaling to about [-1, 1]
        return self.net(feats).masked_fill(self.ks > k_cap, float("-inf"))

    def probs(self, snr_db, w, a_min, k_cap):
        return torch.softmax(self.logits(snr_db, w, a_min, k_cap), dim=-1)

    @torch.no_grad()
    def choose(self, snr_grid, w, a_min, k_cap, val_acc):
        """Lookup table like rule_based_choice: (col, outage) per SNR.  Sends the most probable k.
        Outage = the chosen k's validation accuracy is below a_min (the same definition as for every policy)."""
        g = torch.tensor(snr_grid, dtype=torch.float32)
        full = lambda v: torch.full_like(g, v)
        col = self.logits(g, full(w), full(a_min), k_cap).argmax(-1).numpy()
        return col, val_acc[col, np.arange(len(snr_grid))] < a_min


def train_controller(ce, acc, ks, snr_grid, w_range, a_range, mu, k_max, k_cap, rho=10.0, hidden=32, steps=3000,
                     batch=256, lr=0.01, seed=0, log_every=100):
    """Train pi(k | g, p) on the validation tables.  Returns (controller, history rows).

    ce, acc    L(k, g) and A(k, g) from validation_tables.  The receiver is frozen: only the controller learns.
    w_range    (low, high) of the accuracy weight w; each step draws w log-uniformly in this range and A_min uniformly
    a_range    in `a_range`, so one network covers a whole range of priorities (the three named ones lie inside it).
    Each history row has the expected value of every cost term, averaged over the step's batch.
    """
    ce_t, acc_t = torch.tensor(ce, dtype=torch.float32).T, torch.tensor(acc, dtype=torch.float32).T   # (n_snr, n_k)
    snr_t = torch.tensor(snr_grid, dtype=torch.float32)
    with torch.random.fork_rng():                                    # init does not disturb the caller's random state
        torch.manual_seed(seed)
        ctrl = LearnedController(ks, hidden)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(ctrl.parameters(), lr=lr)
    rate_cost = mu * ctrl.ks / k_max                                 # (n_k): the rate term of each k
    log_w = torch.log(torch.tensor(w_range, dtype=torch.float32))
    rows = []
    for step in range(1, steps + 1):
        g = torch.randint(len(snr_grid), (batch,), generator=rng)
        w = torch.exp(log_w[0] + (log_w[1] - log_w[0]) * torch.rand(batch, generator=rng))
        a = a_range[0] + (a_range[1] - a_range[0]) * torch.rand(batch, generator=rng)
        p = ctrl.probs(snr_t[g], w, a, k_cap)                        # (batch, n_k)
        task = (p * w[:, None] * ce_t[g]).sum(1).mean()
        rate = (p * rate_cost).sum(1).mean()                         # gradient reaches the controller through p
        penalty = (p * rho * F.relu(a[:, None] - acc_t[g])).sum(1).mean()
        loss = task + rate + penalty
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == 1:
            rows.append(dict(step=step, loss=loss.item(), w_task=task.item(), rate=rate.item(),
                             penalty=penalty.item(), mean_symbols=(p * ctrl.ks).sum(1).mean().item()))
    return ctrl, rows


# ------------------------------------------------------------------ the policies that are compared
def policy_columns(name, snr_idx, correct, ks, choice=None, rng=None, k_cap=None):
    """Index into `ks` (one per image) that policy `name` picks.

    snr_idx[i]  index of image i's SNR in the grid
    correct     (N, len(ks)) from correctness_matrix; ONLY the oracle looks at it
    choice      (col, outage) lookup table, for "rule_based" (rule_based_choice) and "learned" (LearnedController.choose)
    """
    ks = np.asarray(ks)
    allowed = np.nonzero(ks <= (ks.max() if k_cap is None else k_cap))[0]
    n = len(snr_idx)
    if name == "fixed_smallest":
        return np.full(n, allowed[0])
    if name == "fixed_largest":
        return np.full(n, allowed[-1])
    if name == "random":
        return rng.choice(allowed, size=n)
    if name in ("rule_based", "learned"):
        return choice[0][snr_idx]
    if name == "oracle":
        # smallest allowed k that classifies this image correctly; if none does, the smallest k (more symbols
        # would not help).  It looks at the labels, so it is an upper bound and cannot be deployed.
        right = correct[:, allowed]
        first = right.argmax(1)
        return np.where(right.any(1), allowed[first], allowed[0])
    raise ValueError(f"unknown policy {name}")


def score(cols, snr_idx, correct, ks, val_acc, w, a_min, mu, k_max, with_outage=True):
    """Test-set score of one policy for one priority.  Returns a dict of numbers.

    accuracy      fraction of images classified correctly (with the noise stored in `correct`)
    mean_symbols  average k sent per image
    utility       mean over images of  w * correct - mu * k / k_max
    outage_rate   fraction of images whose (k, SNR) has validation accuracy below a_min.  Not defined for the oracle.
    """
    ks = np.asarray(ks)
    k_used = ks[cols]
    right = correct[np.arange(len(cols)), cols]
    out = dict(n=len(cols), accuracy=right.mean(), acc_stderr=np.sqrt(right.mean() * (1 - right.mean()) / len(cols)),
               mean_symbols=k_used.mean(), utility=utility(right, k_used, w, mu, k_max).mean())
    out["outage_rate"] = float((val_acc[cols, snr_idx] < a_min).mean()) if with_outage else float("nan")
    return out
