# STATUS (midway version, Nov 17, 2026)

Numbers are never written here by hand; they live in `results/` and are produced by the scripts in the README.

## DONE
1. Repo layout, `config.yaml`, fixed seeds, README with exact reproduce commands.
2. CIFAR-10 loading (train/val/test split; test used only by `evaluate.py`) and a small CNN task classifier.
3. Differentiable AWGN layer with per-sample power normalisation. Test checks measured SNR vs requested (within 0.1 dB, -5 to 20 dB).
4. Conventional baseline: JPEG (q = 10, 30, 50, 90) -> Hamming(7,4) -> BPSK -> AWGN -> decode -> classifier. Tests: BPSK BER vs theory, Hamming single-error correction, lossless header stripping.
5. Learned task-agnostic baseline: conv autoencoder, one model per k, trained over SNR -5..20 dB, frozen classifier on top.
6. Proposed system v1: CNN semantic encoder (fixed k) -> AWGN -> SNR-conditioned VAE receiver + classifier head; loss `L_task + lambda L_rec + mu k/k_max`.
7. Shared evaluation script (accuracy, bandwidth ratio, latency at batch 1, MACs) for every method -> `results/results.csv`.
8. Figures from real runs: `results/accuracy_vs_snr.png`, `results/accuracy_vs_symbols.png`; slide table `results/summary_table.md`.
9. Progress deck generated from the results: `results/ECE627_midway_progress.pptx` (`python make_deck.py`, built on the "Rethinking Calibration for Early-Exit Neural Networks" template).

### Simplifications made (each one stated so you can explain it)
* **CPU-only machine**: 3 latent sizes (k = 16, 64, 256) and 10 epochs for the learned models, 15 for the classifier. On Colab raise `epochs` / add k values in `config.yaml`.
* **Rayleigh fading skipped** (would need retraining all learned models and a soft-decision conventional receiver; more than the 20-minute budget).
* With a **fixed k the rate term `mu*k/k_max` is a constant** (no gradient). It is logged, but only affects training once k is chosen by the controller.
* JPEG header assumed known to the receiver and payload length known (error-free framing); Hamming(7,4) with hard decisions is a deliberately simple code.
* lambda, beta, mu were fixed a priori and not tuned; one training seed per model.

## IN PROGRESS
* **Where the models were trained (read this first).** The variable-rate models, and the fixed-k proposed and autoencoder
  models of seeds 0, 1 and 2 (`*_base_seed*.pt`), were trained on a Colab GPU with the same code and split. The midway
  models (`proposed_k*.pt`, `ae_k*.pt`, `classifier.pt`) were trained on a CPU, and **`results/results.csv`,
  `results_a3.csv` and the midway figures were evaluated with those CPU midway models**. Re-running `evaluate.py` now would
  pick up the Colab seed-0 files instead (new names win over the midway names), so the numbers would change slightly.
  Eighteen variable-rate runs were trained on both devices; `python compare_histories.py <cpu history folder> <colab
  history folder>` -> `results/device_comparison.csv` compares them (small mean difference, typical size about the
  seed-to-seed noise). The CPU-trained variable-rate files are kept outside the repository.
* Variable-rate model (A3): `train_variable.py`, 10 epochs, k in 16/32/64/128/256, seeds 0 to 2. Evaluated with
  `python evaluate.py --out results_a3.csv` -> `results/results_a3.csv` (histories in `results/history/`). One model works
  at all five k, and accuracy rises with k at every SNR. At the same k it is below the separately trained fixed-k proposed
  models (seed 0, CPU midway versions; the gap is largest at k = 256, compare the `variable_rate_k*` and `proposed_k*` rows).
  Probable cause (a guess, not tested): each k sees only a fifth of the training batches. Not tuned. Validation accuracy
  of the variable-rate model was still rising slightly in the last epochs (`results/convergence_table.md`).
* Rate controller (A4), rule-based and learned: `semcom/controller.py`, `run_controller.py`, 15 tests. Outputs
  `results/controller_*.csv` and `controller_choice.png`. Policies compared on utility, accuracy, mean symbols and outage rate:
  fixed smallest, fixed largest, random, rule, learned, per-image oracle. Priorities (w, A_min) and `rho` are assumed values,
  not tuned. One model (seed 0), one SNR draw. Result with the Colab seed-0 model: the rule has the highest utility of the
  deployable policies for routine and standard (using fewer symbols than the largest k); for critical, always sending the
  largest k is slightly better than the rule, and the learned controller ends up sending the largest k everywhere. The
  learned controller sends more symbols than the rule and has lower utility for routine and standard. Probable cause (a
  guess, not tested): its cost uses cross-entropy, which keeps improving with k after accuracy has levelled off. The first
  A4 run (CPU-trained seed-0 model) had the rule tied with the largest k for critical, so that comparison is within noise.
* A1 formulation: `FORMULATION.md` (system model, utility, constraints, priority, symbol table in code names).
* Ablations (A6): `run_ablation.py` -> `results/ablation_table.md`, 3 seeds, test set. Removing the reconstruction loss
  (task loss only) did **not** hurt accuracy; it was higher than the base model. Removing sampling/KL or the SNR input made
  little difference (within seed noise). So in this version the generative part does not improve classification accuracy.
  All variants have the same parameters and MACs. Controller removed = fixed-k rows of `controller_policies.csv`.
* Loss-weight sweep (A5): `run_sweep.py` -> `results/weight_sweep.md` (validation, seed 0, one run per row); mu sweep and
  utility-term plots: `plot_utility.py` -> `results/mu_sweep.*`, `results/utility_terms.png`; weighted loss terms against
  epoch: `results/loss_terms.png`. The base weights were not chosen by this sweep: lambda = 0 and lambda = 1 scored higher
  on validation than lambda = 10, and a large beta (1e-2) was much worse. We keep lambda = 10 and beta = 1e-4 because the
  midway models and all later runs use them, and say so; changing them would mean retraining everything.
* Priority classes (A7): `run_priority.py` -> `results/priority_table.md`, 3 seeds. Weighting automobile and truck raised
  their accuracy and lowered the accuracy of the other classes by a larger amount, and the rule sent fewer symbols when the
  accuracy floor applied to the priority classes only. See the table for the sizes.
* Convergence (A2): `plot_training.py` -> `results/convergence.png`, `convergence_table.md`. All three methods have
  3 seeds (Colab) in these plots. Not done: the task-only ablation as a
  separate convergence curve (it is the `no-rec` variant, in `results/history/`).
* Not done for A4: a latency term in the utility (needs an assumed link rate R).
* Shared training interface: per-epoch history files and `--seed` / `--tag` options. Built and checked
  on Nov 29; waiting for partner review.
* Known weakness being flagged, not yet fixed: the autoencoder baseline's classifier is trained on clean images only, so the baseline is handicapped; the large proposed-vs-AE gap must not be read as a clean win until the classifier is fine-tuned on reconstructions.

## TODO (mapped to the PDF grading tasks)
| PDF task | Item |
|---|---|
| 3. Adaptive mechanism | **Full adaptive rate controller** k(gamma, p): variable-k model (A3), rule-based and learned controllers (A4) are built and scored; not done: latency term, retraining on fading. Random k alone gives no rate-term gradient; the learned controller supplies it |
| 4. Simulation | **Rayleigh fading** (retrain + soft-decision conventional baseline) |
| 4. Simulation | **Changed condition**: class-priority profile done (A7); Rayleigh channel (B3) and a different class distribution not done |
| 4. Simulation | Latent sizes 32 and 128 exist in the variable-rate model; 3 seeds exist for the variable-rate family; the fixed-k models have seed 0 (CPU) plus seeds 1 and 2 |
| 5. Analysis | Ablations done (A6): no reconstruction, no sampling/KL, no SNR input, controller removed. Still to do: write up why reconstruction did not help |
| 5. Analysis | **Hallucination failure cases** with a confidence or fallback mechanism (e.g. low confidence -> request more symbols) |
| 5. Analysis | **When sending more bits beats the generative prior** (SNR/k region; use the JPEG high-SNR result as the starting point) |
| 2. Metrics | Semantic-fidelity and confidence/hallucination-rate metrics (not measured yet); explain why PSNR/SSIM alone is insufficient |
| Baselines | Stronger baselines: fine-tune the classifier on AE reconstructions and JPEG outputs; a stronger channel code (LDPC) |
| 1. Formulation | Written in `FORMULATION.md`; report text still to be written |
| Report | Final report + code due Sun Dec 13, 2026 (Gradescope); interview Tue Dec 15 |
