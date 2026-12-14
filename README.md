# Mission-Aware Generative Semantic Communications for UAV/NTN (ECE 627/527, Project 5) - MIDWAY VERSION

A small, reproducible pipeline that compares three ways of delivering a CIFAR-10 classification
**mission** over a noisy, bandwidth-limited (UAV/satellite-like) AWGN link:

| | method | what is sent | receiver |
|---|---|---|---|
| 1 | **Conventional**: JPEG -> Hamming(7,4) -> BPSK | coded JPEG bits | JPEG decode -> task classifier |
| 2 | **Learned, task-agnostic**: conv autoencoder (MSE) | k real symbols | decoder -> task classifier |
| 3 | **Proposed**: task-aware CNN encoder | k real symbols | conditional-VAE receiver with a classifier head |

See [STATUS.md](STATUS.md) for what is DONE / IN PROGRESS / TODO. The numbers and figures from experiments in
`results/` are produced by the commands below, not typed in by hand.

## Reproduce (exact commands)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/Mac/Colab: source .venv/bin/activate
pip install -r requirements.txt          # Colab: only `pip install pyyaml` is needed

python -m pytest -q tests                # unit tests (channel SNR check, Hamming code, JPEG, MAC counter, run files)
python train_classifier.py               # task model         -> checkpoints/classifier.pt   (~7 min CPU)
python train_ae.py                       # AE baselines       -> checkpoints/ae_k*.pt        (~15 min CPU)
python train_proposed.py                 # proposed system    -> checkpoints/proposed_k*.pt  (~15 min CPU)
python train_variable.py                 # variable-rate proposed model (one model, any k) -> checkpoints/variable_rate_*.pt
python evaluate.py                       # all methods, all SNRs -> results/results.csv      (~5 min CPU)
python evaluate.py --out results_a3.csv  # same, written to a separate file (the run that includes variable_rate_k*)
python run_controller.py                 # rule-based rate controller vs fixed / random / oracle k -> results/controller_*.csv, .png  (~1 min)

# ablations (A6), weight sweeps (A5), priority classes (A7): variants of the variable-rate model, ~7 min CPU each, seeds 0 1 2
python train_variable.py --lambda-rec 0 --tag no-rec --seed 0              # no reconstruction loss (task only)
python train_variable.py --deterministic --beta-kl 0 --tag deterministic --seed 0   # receiver without sampling / KL
python train_variable.py --no-snr-input --tag no-snr --seed 0              # receiver not told the SNR
python train_variable.py --lambda-rec 1 --tag lam1 --seed 0                # sweeps: lam1, lam30 (--lambda-rec 30),
python train_variable.py --beta-kl 0.001 --tag beta1e-3 --seed 0           #   beta1e-3, beta1e-2 (--beta-kl 0.01)
python train_variable.py --priority-classes 1 9 --priority-weight 5 --tag priority --seed 0   # A7
python train_variable.py --seed 1        # more seeds of the base model (also: train_proposed.py --seed 1, train_ae.py --seed 1)
python run_ablation.py                   # ablation table over seeds (test set)  -> results/ablation_table.md
python run_sweep.py                      # lambda / beta sweep table (validation) -> results/weight_sweep.md
python plot_utility.py                   # utility terms against k, mu sweep (validation) -> results/utility_terms.png, mu_sweep.*
python plot_training.py                  # convergence curves, loss terms, convergence table (history files only)
python run_priority.py                   # A7: per-class accuracy and controller k, base vs priority model
python compare_histories.py DIR_A DIR_B  # check that two devices gave the same training results (history folders)
python make_figures.py                   # -> results/accuracy_vs_snr.png, accuracy_vs_symbols.png, summary_table.md/.csv
python make_deck.py                      # -> results/ECE627_midway_progress.pptx (built on the course template deck placed in results/; numbers and takeaways generated from the CSV)
```

* **Figure 1** (accuracy vs SNR, all three methods): `results/accuracy_vs_snr.png`
* **Figure 2** (accuracy vs symbols sent, 3 latent sizes + JPEG qualities): `results/accuracy_vs_symbols.png`
* Raw numbers: `results/results.csv` (one row per method x SNR); slide table: `results/summary_table.md`.
* Colab (T4): runtime -> GPU, clone/upload the repo, run the same commands. Everything uses CUDA when present.
  Training is much faster there, so you may raise `epochs` or add k values (e.g. 32, 128) in `config.yaml`.
* Everything is seeded (`seed` in `config.yaml`). Reruns on the same machine give the same numbers; CPU vs GPU
  runs will differ slightly (different floating point / RNG streams). Latency depends on the machine.
* Quick smoke test (use `--tag smoke` so real models and results are not overwritten; needs a trained classifier):
  `python train_proposed.py --k 16 --epochs 1 --tag smoke`, then `python evaluate.py --tag smoke --n_test 500`.

### Seeds, variants and training history

* Each trained model is saved as `checkpoints/<model>_<tag>_seed<s>.pt`. Training also writes
  `results/history/<same name>.csv`, one row per epoch: train and validation loss, every loss term raw and weighted
  (`w_` columns, which add up to the loss), validation accuracy, parameter count and times. Columns are described
  in `semcom/runs.py`. Train loss uses augmented images and changing weights, so it is not measured under the same
  conditions as validation loss.
* `--seed` sets the training seed (default: `seed` in the config). The train/validation split and the test noise do
  not change with it. `--tag` names a variant (default `base`). For an ablation or sweep, copy `config.yaml`, change
  the copy and run with `--config <copy> --tag <name>`.
* `--clf-tag` / `--clf-seed` choose the frozen task classifier for `train_ae.py` and `evaluate.py`.
* `evaluate.py --tag <name> --seed <s>` loads that run and writes its own CSV (for example
  `results/results_base_seed1.csv`). Only the default selection writes `results.csv`.
* Rerunning the same tag and seed overwrites that run's checkpoint and history.
* Midway checkpoints named `<model>.pt` still load as tag `base` with the config seed, with a printed note. They were
  trained before history logging, so they have no history file.

### Evidence: fair baselines, fading, metrics, fallback, trade-offs (tasks B1-B7)

Run after the models above exist (they need `checkpoints/classifier_*`, `ae_k*`, `proposed_k*`, `variable_rate_*`).
Every number comes from these commands; settings are in the person-B section at the end of `config.yaml`.

```bash
python finetune_classifier.py                       # B1: classifier fine-tuned on AE and JPEG outputs -> checkpoints/classifier_ft-*_seed0.pt
python evaluate_extended.py --suite baselines       # B1+B2: all methods under AWGN, incl. DCT analog and digital bound -> results/extended_baselines.csv
python evaluate_extended.py --suite fading          # B3: Rayleigh block fading, perfect and average-only CSI    -> results/extended_fading.csv
python evaluate_extended.py --suite mismatch        # B3: SNR estimate errors, SNRs outside the training range  -> results/extended_mismatch.csv
python run_reliability.py                           # B4+B6: calibration, fidelity, failure cases, fallback      -> results/reliability_*.csv, fallback_*.csv
python run_tradeoffs.py                             # B5+B7: goodput, more bits vs prior, trade-off table        -> results/goodput.*, more_bits.*, tradeoffs_table.*
```

Retraining on Rayleigh fading (B3) and the 2x2 table (trained on AWGN / fading, tested on AWGN / fading):

```bash
python train_ae.py --fading rayleigh --tag rayleigh
python train_proposed.py --fading rayleigh --tag rayleigh
python train_variable.py --fading rayleigh --tag rayleigh
python evaluate_extended.py --suite baselines --tag rayleigh --learned-only
python evaluate_extended.py --suite fading --tag rayleigh --learned-only
python evaluate_extended.py --plot                  # -> results/fading_2x2.csv/.md
```

Add `--n_test 500` to the evaluation scripts for a quick check.  `python evaluate_extended.py --plot` redraws the
figures from the CSV files.

* **Fine-tuned baselines (B1).** A copy of the task classifier is fine-tuned for 3 epochs on the outputs of each
  autoencoder (one copy per k) and of the JPEG pipeline (quality drawn per batch), over the training SNR range.
  Both the frozen and the fine-tuned versions are reported (`classifier` column).
* **DCT analog (B2).** The k lowest-frequency DCT coefficients are sent as k real channel uses at unit power, the same
  k and power as the learned methods.  The receiver uses a per-coefficient linear MMSE estimate fitted on training
  images.  Side information: one power scale factor per image, assumed known.
* **Digital bound (B2).** JPEG (resolutions 32/16/8, qualities 5-90) over an ideal code at the Shannon capacity
  `0.5*log2(1+SNR)` bits per real channel use.  The largest file that fits n channel uses is sent error-free; if none
  fits, the image is an outage.  It is a bound: no real code reaches capacity.
* **Fading (B3).** One Rayleigh fade per image, `|h|^2 ~ Exp(1)`; instantaneous SNR = average SNR + 10 log10 |h|^2,
  floored 30 dB below the average.  The sampler is `semcom/channel.py: instantaneous_snr_db / sample_snr_db`; the
  training scripts use it with `--fading rayleigh` (models saved with `--tag rayleigh`).  Models trained on AWGN are
  tested on fading, and the learned models are also retrained on fading (2x2 table).  CSI "perfect": the receiver is told the instantaneous SNR;
  "average": only the average SNR.  The same fades are used for every method.
* **SNR uncertainty (B3).** Receivers told the true SNR plus Gaussian error (1 and 3 dB), and tested at SNRs outside
  the training range.  JPEG with hard decisions does not use the SNR.  The digital bound picks its rate from the told
  SNR and fails if that rate is above the true capacity.
* **Reliability and fallback (B4, B6).** ECE, confident-but-wrong rate, accuracy at coverage; PSNR/SSIM of the
  receiver's regenerated image; feature similarity and prediction agreement as semantic fidelity; AUROC of each as a
  predictor of a correct decision.  Fallback: if the confidence is below a threshold (chosen on validation), the
  variable-rate system asks for the next k; at k = 256 a low-confidence answer is flagged as unreliable.
* **Traffic and trade-offs (B5, B7).** The link rate R = 20,000 real channel uses per second is an **assumed** value.
  Goodput = min(images per second, R / channel uses) x accuracy.  Overhead bits are assumed values in `config.yaml`.

## Results (midway, AWGN, CIFAR-10 test set, 10,000 images, one training seed)

| method | acc@0dB (low) | acc@10dB (mid) | acc@20dB (high) | bandwidth_ratio | latency_ms | MACs_total_M |
|---|---|---|---|---|---|---|
| jpeg_q10 | 10.4% | 50.5% | 50.5% | 0.3385 | 1.25 | 9.88 |
| jpeg_q30 | 10.3% | 66.8% | 66.9% | 0.6795 | 1.13 | 9.88 |
| jpeg_q50 | 10.4% | 71.7% | 71.8% | 0.9168 | 1.10 | 9.88 |
| jpeg_q90 | 10.3% | 80.2% | 80.4% | 2.1965 | 1.27 | 9.88 |
| ae_k16 | 16.1% | 19.3% | 20.5% | 0.0052 | 1.56 | 25.20 |
| ae_k64 | 20.4% | 23.5% | 24.4% | 0.0208 | 1.46 | 25.50 |
| ae_k256 | 24.9% | 31.7% | 34.4% | 0.0833 | 1.84 | 26.68 |
| proposed_k16 | 59.3% | 70.7% | 72.2% | 0.0052 | 0.68 | 10.73 |
| proposed_k64 | 69.1% | 73.4% | 73.5% | 0.0208 | 0.71 | 10.84 |
| proposed_k256 | 74.1% | 76.3% | 76.5% | 0.0833 | 0.80 | 11.28 |

AWGN channel, CIFAR-10 test set (n=10000). Clean-image reference accuracy (no channel): 83.3%. Latency = median ms per single image, whole chain, device=cpu. MACs_total_M: millions of multiply-accumulates per image (JPEG row = classifier only; codec not counted). Bandwidth ratio = real channel uses / 3072.

Reading these honestly:

* The proposed system has higher accuracy than the task-agnostic autoencoder at every (k, SNR) in the grid, and degrades gracefully
  as SNR falls. **This comparison is confounded**: the autoencoder's output goes to a classifier trained only on clean images,
  and a reconstruction-only objective gives blurry images, so that baseline is handicapped. A fairer (stronger) baseline would
  fine-tune the classifier on reconstructions - TODO.
* JPEG + Hamming(7,4) + BPSK has a cliff: it is near chance at 0 dB and only reaches its plateau from about 7.5-10 dB. At high SNR its
  best setting (q=90) is **more accurate than the proposed system** (see table) but uses about 26x more channel uses than proposed k=256.
  Hamming(7,4) is a weak code, so a stronger code would move the cliff to lower SNR.
* The proposed system at high SNR stays below the clean-image reference accuracy: the task-aware encoder is small and trained for
  only 10 CPU epochs.
* Latency/MACs: the numbers are from one CPU and are single-sample wall-clock times; JPEG latency includes the Python codec.

## Definitions used in every script

* **Channel**: real-valued AWGN, `y = x + n`. Transmitted symbols are scaled to unit average power per symbol, so
  **SNR = 1/sigma^2** per channel use (`semcom/channel.py`; `tests/test_channel.py` measures the SNR it produces).
* **Symbol / channel use** = one real number sent over the channel. (Two = one complex QAM symbol.)
* **Bandwidth ratio** = real channel uses per image / 3072, where 3072 = 3x32x32 source samples.
  For reference, sending the raw 8-bit image with BPSK would be ratio 8.
* **Task accuracy** = top-1 CIFAR-10 accuracy on the 10,000 test images after the whole chain.
* **Latency** = median wall-clock time to push ONE image (batch size 1) through the whole chain
  (encoder, channel simulation, decoder, classifier) on the machine that ran `evaluate.py` (recorded in
  `results/run_info.json`). It is compute latency, not air time.
* **MACs** = multiply-accumulates per image (conv, transposed conv, linear layers; counted with forward hooks,
  `semcom/utils.py::count_macs`) as a hardware-independent energy proxy. For the JPEG row only the classifier is
  counted (the codec and Hamming code are not neural and are not counted - their cost is not zero).
* **Error bars**: `acc_stderr` in the CSV is the binomial standard error from the finite test set (about +-0.5 percentage
  points near 50%). It does not include training-seed variance (one seed per model in this midway version).

## The three methods in detail

**Task model** (`semcom/models.py::Classifier`): 6-conv VGG-style CNN, 73k parameters, 9.9M MACs, trained on clean
CIFAR-10 images (flip/crop augmentation), then frozen. It is the "task model" behind methods 1 and 2.
Not adapted to JPEG artefacts or autoencoder reconstructions (fine-tuning it on them would strengthen both baselines - TODO).

**1. Conventional** (`semcom/jpeg_pipeline.py`): Pillow JPEG at quality q in {10,30,50,90} -> Hamming(7,4) -> BPSK ->
AWGN -> hard decision -> Hamming decode -> JPEG decode -> classifier. Simplifications: the JPEG header depends only on q
and is assumed known to the receiver (asserted); payload length is known (error-free framing); Hamming(7,4) is weaker than
LDPC/turbo codes, so this baseline is not state of the art; a bitstream that cannot be decoded is replaced by a gray image and
counted (`decode_fail_rate`).

**2. Task-agnostic learned baseline** (`semcom/models.py::Autoencoder`, `train_ae.py`): conv encoder (3 conv + FC) ->
k symbols -> power norm -> AWGN -> decoder. Trained ONLY on pixel MSE with SNR drawn uniformly from [-5, 20] dB per
sample. Its decoder also receives the SNR. The frozen classifier then runs on the reconstruction.

**3. Proposed, first version** (`semcom/models.py::ProposedSystem`, `train_proposed.py`):
* *Semantic encoder*: the same lightweight CNN architecture as the AE encoder (so differences come from the
  objective and receiver, not encoder size), output = latent z of k dims, **k fixed per trained model**.
* *Channel*: same AWGN layer, SNR ~ U[-5, 20] dB per training sample.
* *Receiver*: conditional-VAE style. From the noisy latent and the SNR it infers a 64-d latent h with a Gaussian posterior
  (mu, logvar); a **classifier head** maps h to class logits (the mission output) and a **decoder** can regenerate the image.
  At inference h = mu and only encoder+head run (the decoder is optional; its MACs are listed in `macs_note`).
* *Loss*: `L = L_task + lambda * L_rec + mu * k / k_max`, with `L_task` = cross-entropy, `L_rec` = MSE(regenerated, original)
  + beta * KL(q(h|y,snr) || N(0,I)), lambda = 10, beta = 1e-4, mu = 0.1 (fixed a priori so the terms have comparable
  magnitude; **not tuned**). **With a fixed k the rate term is a constant and has no gradient**; it is computed and logged but only
  affects learning once k becomes a decision (rate controller, TODO).
* This is a lightweight VAE surrogate, not the diffusion model of the reference paper.

**Proposed, variable rate** (`semcom/models.py::VariableRateSystem`, `train_variable.py`): one model that can send any
k in `variable_rate.k_list` (config.yaml) instead of one model per k. The encoder always makes `k_max` numbers and only
the first k are sent; the batch's k is drawn at random during training. Power is normalised over the k numbers that
are sent, so the SNR means the same at every k. The receiver is the same conditional VAE, and it is also told k.
A random k does not give the rate term a gradient; that needs a controller that chooses k. `evaluate.py` adds one
method per k (`variable_rate_k16`, ...) when a `variable_rate` checkpoint exists.
Result of the run in `results/results_a3.csv` (seed 0, 10 epochs, trained on a Colab GPU; see STATUS.md): one model works at k = 16, 32, 64, 128, 256 and
accuracy rises with k at every SNR, but at the same k it is a little below the separately trained `proposed_k*` models,
most at k = 256. Not tuned; a likely cause (untested) is that each k sees only a fifth of the training batches.

**Rate controller, rule-based** (`semcom/controller.py`, `run_controller.py`, `controller:` in config.yaml): picks k from
the SNR and a mission priority. From the validation split it builds a table A(k, g) of accuracy at every k and SNR. For
a priority (w, A_min) it chooses, at each SNR, the k with the highest utility `U = w * A - mu * k / k_max` among the k
that satisfy `k <= k_cap` and `A >= A_min`. If no k does, that SNR is an **outage**: it is counted and reported, and the
controller still sends the k with the best validation accuracy. The test set is used only for scoring. Every test image
gets one SNR from the evaluation grid and one fixed noise draw per k, the same for every policy. Compared policies:
fixed smallest k, fixed largest k, random k, the rule, and a per-image oracle. The oracle picks the smallest k whose
noise draw classifies the image correctly, so it uses the labels and the luck of up to five noise draws; it is an upper
bound that cannot be deployed, and its accuracy can exceed the largest k's. The three priorities (`routine`, `standard`,
`critical`) are assumed values set before looking at results; they are not tuned and are swept in task A5. The controller
knows the exact SNR. The rule is not learned: the rate term changes its decisions, not any training weights.

**Rate controller, learned** (`LearnedController`, `train_controller` in `semcom/controller.py`): a small network
`pi(k | SNR, w, A_min)` trained, with the receiver frozen, on the validation tables to minimise the expected cost
`sum_k pi(k) * [w * L_task(k, g) + mu * k / k_max + rho * max(0, A_min - A(k, g))]`. Here `L_task` is the validation
cross-entropy, so the rate term depends on the controller's weights and **has a gradient**. The accuracy floor is a soft
penalty (`rho` is assumed, not tuned); the bandwidth cap is hard. Each training step draws random (SNR, w, A_min) from the
range spanned by the three priorities, and at test time the controller sends its most probable k. Because `pi` depends
only on (SNR, priority), it can at best match a lookup table. It is scored on the same test draws as the rule.
Its training curve (each cost term and the expected symbols) is saved to `results/controller_learned_history.csv`.

## Honest caveats of the midway version

* One training seed per model; CPU-trained for 10 epochs (3 latent sizes), so the learned models are small and under-trained
  relative to what a GPU run could do. Do not read absolute accuracy as the final result.
* The proposed receiver and the AE decoder both get the SNR as input (same assumption for both).
* The baselines are not tuned either; the conventional baseline uses a weak code on purpose (simplicity).
* AWGN only. Rayleigh fading, the rate controller, ablations, hallucination analysis: see TODO in STATUS.md.

## Layout

```
config.yaml          every hyper-parameter (SNR ranges, k values, epochs, ...)
semcom/              channel.py  data.py  models.py  jpeg_pipeline.py  methods.py (common interface)  utils.py (seed, MACs)
                     runs.py (checkpoint names, --tag / --seed, training history)
train_classifier.py  train_ae.py  train_proposed.py   training scripts
evaluate.py          ONE shared evaluation script for all methods -> results/results.csv
make_figures.py      results.csv -> PNGs + slide table
tests/               test_channel.py (measured SNR), test_jpeg_pipeline.py (Hamming/BPSK/JPEG), test_utils.py (MACs, seeds),
                     test_runs.py (run files, history, loss terms)
results/             committed CSV / PNG / table outputs
checkpoints/         trained weights (gitignored; recreated by train_*.py)
```

## References and credits

* E. Grassucci, S. Barbarossa, D. Comminiello, "Generative Semantic Communication: Diffusion Models Beyond Bit Recovery,"
  *IEEE Trans. Cognitive Communications and Networking*, vol. 12, 2026 - primary reference for the problem framing. **No code or
  pretrained weights from the paper are used**; the generative receiver here is our own small conditional VAE.
* A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," 2009 - CIFAR-10 dataset (downloaded via torchvision).
* E. Bourtsoulatze, D. Burth Kurka, D. Gunduz, "Deep Joint Source-Channel Coding for Wireless Image Transmission,"
  *IEEE TCCN* 5(3), 2019 - idea of the learned encoder -> power-normalised AWGN layer -> decoder structure used for the AE baseline.
* D. P. Kingma, M. Welling, "Auto-Encoding Variational Bayes," 2014 - VAE / reparameterisation trick.
* Hamming(7,4) code and BPSK: textbook constructions, implemented from scratch in `semcom/jpeg_pipeline.py`.
* Libraries: PyTorch and torchvision (models, training, CIFAR-10 loader), NumPy, pandas, Matplotlib, Pillow (JPEG encoder/decoder, libjpeg),
  PyYAML, pytest. No other external code, datasets or pretrained models.
