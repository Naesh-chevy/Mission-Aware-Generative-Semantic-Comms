# Problem formulation (task A1)

This file defines the problem the code solves, in the same names the code uses. Values quoted here are the settings in
`config.yaml`. They are design choices, not results. Every result lives in `results/` and is produced by the scripts in the
README.

## 1. System model

* **Source.** A UAV camera produces an image `x` (CIFAR-10 stands in for it: 3 x 32 x 32 pixels, 3072 numbers).
* **Task.** The receiver does not need the picture. It needs the class label `y` of the image (10 classes). The task output
  is a class prediction `y_hat`.
* **Link.** The UAV sends `k` real numbers (channel uses) per image over a real-valued AWGN channel. The sent numbers are
  scaled to unit average power, so `SNR = 1 / noise variance`, and the average SNR `g` is between -5 and 20 dB.
  The *bandwidth ratio* is `k / 3072`.
* **Encoder** (on the UAV): a CNN that maps `x` to `k_max = 256` numbers. Only the first `k` are sent
  (`semcom/models.py::VariableRateSystem`).
* **Receiver** (on the ground side): a conditional VAE-style network. It is told `g` and `k`, forms a 64-dimensional latent
  `h`, and a classifier head turns `h` into `y_hat`. During training an image decoder regenerates `x` from `h`. At
  inference the decoder is not run.
* **Rate controller.** A decision rule that picks `k` from `g` and the mission priority `p` (section 4).
* **What is assumed known.** The receivers and the controller are given the exact SNR. Fading is not in the model yet
  (see section 6).

## 2. Objective (what the system should do)

For each image, send as few numbers as possible while the task result is good enough for the mission. Two things trade
against each other: **task accuracy** `A(k, g)` goes up with `k` (more numbers arrive), and the **cost of sending** goes up
with `k` (bandwidth, air time).

**Utility** of sending `k` numbers at SNR `g` under mission priority `p`:

    U(k | g, p) = w_p * A(k, g) - mu * k / k_max

* `A(k, g)` is the task accuracy of the variable-rate model. The controller estimates it on the validation split and scores
  itself on the test split.
* `mu` is the cost of sending all `k_max` numbers, in the same units as `w_p * A` (`variable_rate.mu_rate`, 0.1);
  sending `k` costs `mu * k / k_max`.
* `w_p` is how much the mission values accuracy (section 4).

The **controller's problem**: for each `(g, p)` pick `k` to maximise `U`, subject to the constraints below.

A latency term `nu * T(k) / T_max` (air time `k / R` plus compute time) was considered. It needs an assumed link rate `R`,
so it is **not implemented**. The bandwidth cap `k_cap` stands in for a latency limit.

## 3. Constraints and the quality requirement

| Constraint | Meaning | Where in the code |
|---|---|---|
| `k <= k_cap` | The link allows at most `k_cap` numbers per image (bandwidth or latency limit). Default `k_cap = k_max = 256`. | `controller.k_cap`, `--k-cap` |
| `A(k, g) >= A_min(p)` | **Task-quality requirement.** The mission accepts the result only if accuracy is at least `A_min`. | `controller.profiles.*.a_min` |

If no `k <= k_cap` satisfies the quality requirement at some `g`, that case is an **outage**. The system reports it
(`outage_rate` in `results/controller_policies.csv`) and still sends the most accurate allowed `k`, so the image gets a
best effort. An outage is therefore a statement about the *expected* accuracy at that SNR, not about a single image.

## 4. Mission priority

Priority has two parts.

1. **How much is sent.** A priority `p` is a pair `(w_p, A_min(p))`. A critical mission has a larger `w_p` (accuracy is worth
   more symbols) and a higher floor. The three profiles in `config.yaml` are assumed values set before looking at
   controller results: `routine` (1, 0.40), `standard` (3, 0.60), `critical` (10, 0.70).
2. **What is sent.** A class-priority profile weights the task loss of high-priority classes during training, so the
   encoder spends its capacity on them. Scenario used (task A7): automobile and truck count five times as much
   (`train_variable.py --priority-classes 1 9 --priority-weight 5`).

## 5. How the learned parts connect to the objective

* Training loss of the proposed model: `L = L_task + lambda * L_rec + mu * k / k_max`, with `L_task` the cross-entropy of
  the classifier head, `L_rec = MSE + beta * KL` the regeneration loss, `lambda = 10`, `beta = 1e-4`.
  With a random or fixed `k` the rate term has **no gradient**. It only affects learning when `k` is a decision.
* The **learned controller** `pi(k | g, p)` makes it one: it is trained on
  `sum_k pi(k) * [w_p * L_task(k, g) + mu * k / k_max + rho * max(0, A_min - A(k, g))]`, so the rate term depends on the
  controller's weights. The rule-based controller uses the same quantities without learning.

## 6. Traffic model and channels (partly not implemented)

* **Traffic.** If the UAV produces `lambda_img` images per second over a link of `R` channel uses per second, each image
  gets `k_cap = floor(R / lambda_img)` numbers. `R` and `lambda_img` would be assumed values that the report must state.
  The code takes `k_cap` directly and does not model `R`, so goodput (correct on-time images per second) is not computed.
* **Fading.** The team decision is to retrain the learned models on Rayleigh fading (one fade per image,
  `fade^2 ~ Exp(1)`, perfect channel knowledge for every method). The sampler is task B3. Until it exists,
  `train_variable.py::training_snr` accepts only `fading="none"`.

## 7. Table of symbols

| Symbol | Meaning | Name in the code |
|---|---|---|
| `x`, `y`, `y_hat` | image, true class, predicted class | `xb`, `yb`, `logits.argmax(1)` |
| `k` | real channel uses sent per image | `k`, `ks` (list `variable_rate.k_list`) |
| `k_max` | numbers the encoder produces; rate normaliser | `k_max` |
| `k_cap` | most numbers the link allows | `k_cap` |
| `g` | average SNR in dB | `snr_db`, `grid` |
| `A(k, g)` | task accuracy (validation table) | `val_acc` |
| `L_task(k, g)` | cross-entropy of the task head (validation table) | `val_ce` |
| `p = (w_p, A_min)` | mission priority | `profiles`, `w`, `a_min` |
| `w_p` | weight on accuracy in the utility | `w` |
| `A_min(p)` | minimum acceptable accuracy | `a_min` |
| `mu` | weight of the rate term | `mu`, `mu_rate` |
| `U(k` given `g, p)` | utility | `utility(...)` in `semcom/controller.py` |
| `lambda`, `beta` | weight of `L_rec`, weight of KL inside it | `lambda_rec`, `beta_kl` |
| `rho` | weight of the soft accuracy-floor penalty (learned controller) | `rho` |
| `pi(k` given `g, p)` | learned controller | `LearnedController` |
| `h` | receiver latent (64 numbers) | `hidden = 64`, `mu`/`logvar` in the receiver |
| outage | no allowed `k` reaches `A_min` at that SNR | `outage`, `outage_rate` |
| bandwidth ratio | `k / 3072` | `bandwidth_ratio` |
