Test accuracy (%). Trained on -> tested on; average SNR; perfect CSI; AE with the frozen classifier.

| method | SNR (dB) | AWGN -> AWGN | AWGN -> Rayleigh | Rayleigh -> AWGN | Rayleigh -> Rayleigh |
|---|---|---|---|---|---|
| ae_k16 | 0 | 15.9 | 14.9 | 15.8 | 14.7 |
| ae_k16 | 10 | 19.1 | 18.5 | 18.8 | 18.2 |
| ae_k16 | 20 | 20.3 | 19.8 | 20.1 | 19.8 |
| ae_k256 | 0 | 24.7 | 22.9 | 22.9 | 21.2 |
| ae_k256 | 10 | 32.3 | 29.9 | 26.3 | 25.4 |
| ae_k256 | 20 | 34.8 | 33.9 | 27.4 | 27.1 |
| ae_k64 | 0 | 20.3 | 18.6 | 19.1 | 17.6 |
| ae_k64 | 10 | 22.9 | 21.9 | 22.2 | 21.2 |
| ae_k64 | 20 | 24.1 | 23.9 | 22.8 | 22.5 |
| proposed_k16 | 0 | 60.1 | 51.2 | 58.1 | 49.5 |
| proposed_k16 | 10 | 71.0 | 67.4 | 68.9 | 65.6 |
| proposed_k16 | 20 | 72.5 | 71.9 | 70.5 | 69.8 |
| proposed_k256 | 0 | 74.2 | 69.5 | 73.5 | 69.8 |
| proposed_k256 | 10 | 76.2 | 75.4 | 75.1 | 74.4 |
| proposed_k256 | 20 | 76.7 | 76.6 | 75.1 | 75.1 |
| proposed_k64 | 0 | 68.3 | 61.4 | 67.8 | 61.1 |
| proposed_k64 | 10 | 72.7 | 71.1 | 72.1 | 70.4 |
| proposed_k64 | 20 | 72.6 | 72.2 | 72.6 | 72.2 |
| variable_rate_k128 | 0 | 70.1 | 64.8 | 69.1 | 64.4 |
| variable_rate_k128 | 10 | 73.1 | 72.0 | 70.7 | 69.6 |
| variable_rate_k128 | 20 | 73.3 | 73.2 | 70.7 | 70.5 |
| variable_rate_k16 | 0 | 57.8 | 49.3 | 57.7 | 49.5 |
| variable_rate_k16 | 10 | 68.8 | 65.4 | 67.3 | 63.6 |
| variable_rate_k16 | 20 | 70.2 | 69.6 | 68.3 | 67.5 |
| variable_rate_k256 | 0 | 72.0 | 67.6 | 69.9 | 65.8 |
| variable_rate_k256 | 10 | 73.3 | 72.6 | 71.1 | 70.8 |
| variable_rate_k256 | 20 | 73.7 | 73.5 | 71.0 | 70.8 |
| variable_rate_k32 | 0 | 64.0 | 55.6 | 62.9 | 55.1 |
| variable_rate_k32 | 10 | 70.8 | 68.5 | 68.9 | 66.6 |
| variable_rate_k32 | 20 | 71.9 | 71.4 | 69.9 | 69.7 |
| variable_rate_k64 | 0 | 69.2 | 62.0 | 66.1 | 60.5 |
| variable_rate_k64 | 10 | 72.5 | 71.1 | 69.8 | 68.2 |
| variable_rate_k64 | 20 | 72.8 | 72.7 | 70.2 | 70.0 |
