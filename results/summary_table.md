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
