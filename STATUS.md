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
* Shared training interface: per-epoch history files and `--seed` / `--tag` options. Built and checked
  on Nov 29; waiting for partner review. No full training run has produced history files yet.
* Known weakness being flagged, not yet fixed: the autoencoder baseline's classifier is trained on clean images only, so the baseline is handicapped; the large proposed-vs-AE gap must not be read as a clean win until the classifier is fine-tuned on reconstructions.

## TODO (mapped to the PDF grading tasks)
| PDF task | Item |
|---|---|
| 3. Adaptive mechanism | **Full adaptive rate controller** k(gamma, p): train one model over variable k; rule-based controller first, then learned. Random k alone gives the rate term no gradient; it needs a learned choice of k |
| 4. Simulation | **Rayleigh fading** (retrain + soft-decision conventional baseline) |
| 4. Simulation | **Changed condition**: different class distribution, channel type, or mission-priority profile |
| 4. Simulation | More latent sizes (32, 128) and multiple training seeds with error bars |
| 5. Analysis | **Ablation** of the generative prior (receiver without VAE branch, lambda = 0) and of the controller |
| 5. Analysis | **Hallucination failure cases** with a confidence or fallback mechanism (e.g. low confidence -> request more symbols) |
| 5. Analysis | **When sending more bits beats the generative prior** (SNR/k region; use the JPEG high-SNR result as the starting point) |
| 2. Metrics | Semantic-fidelity and confidence/hallucination-rate metrics (not measured yet); explain why PSNR/SSIM alone is insufficient |
| Baselines | Stronger baselines: fine-tune the classifier on AE reconstructions and JPEG outputs; a stronger channel code (LDPC) |
| 1. Formulation | Formal problem statement, bandwidth cap and accuracy floor as constraints, mission-priority definition |
| Report | Final report + code due Sun Dec 13, 2026 (Gradescope); interview Tue Dec 15 |
