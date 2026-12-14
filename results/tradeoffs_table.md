Trade-offs at 10 dB AWGN (controller rows: SNR drawn per image from the grid).

| method | classifier | accuracy | channel_uses | tx_energy_vs_proposed_k64 | macs_tx | macs_rx | params_tx | params_rx | latency_ms | training_min_per_seed | overhead_bits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ae_k16 | fine-tuned | 0.361 | 16 | 0.25 | 1.06e+07 | 1.46e+07 | 1.31e+05 | 1.88e+05 | 1.56 | 3.48 | 0 |
| ae_k64 | fine-tuned | 0.493 | 64 | 1 | 1.07e+07 | 1.48e+07 | 2.29e+05 | 3.85e+05 | 1.46 | 3.55 | 0 |
| ae_k256 | fine-tuned | 0.625 | 256 | 4 | 1.11e+07 | 1.56e+07 | 6.22e+05 | 1.17e+06 | 1.84 | 3.45 | 0 |
| dct_k16 | frozen | 0.115 | 16 | 0.25 | 1.97e+05 | 1.01e+07 | 0 | 7.3e+04 |  |  | 16 |
| dct_k32 | frozen | 0.129 | 32 | 0.5 | 1.97e+05 | 1.01e+07 | 0 | 7.3e+04 |  |  | 16 |
| dct_k64 | frozen | 0.158 | 64 | 1 | 1.97e+05 | 1.01e+07 | 0 | 7.3e+04 |  |  | 16 |
| dct_k128 | frozen | 0.194 | 128 | 2 | 1.97e+05 | 1.01e+07 | 0 | 7.3e+04 |  |  | 16 |
| dct_k256 | frozen | 0.201 | 256 | 4 | 1.97e+05 | 1.01e+07 | 0 | 7.3e+04 |  |  | 16 |
| digital_bound_k16 | frozen | 0.1 | 16 | 0.25 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| digital_bound_k32 | frozen | 0.119 | 32 | 0.5 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| digital_bound_k64 | frozen | 0.2 | 64 | 1 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| digital_bound_k128 | frozen | 0.22 | 128 | 2 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| digital_bound_k256 | frozen | 0.291 | 256 | 4 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| digital_bound_k512 | frozen | 0.337 | 512 | 8 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| digital_bound_k1024 | frozen | 0.681 | 1.02e+03 | 16 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| digital_bound_k2048 | frozen | 0.78 | 2.05e+03 | 32 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| digital_bound_k4096 | frozen | 0.808 | 4.1e+03 | 64 |  | 9.88e+06 | 0 | 7.3e+04 |  |  | 24 |
| jpeg_q10 | fine-tuned | 0.637 | 1.04e+03 | 16.2 |  | 9.88e+06 | 0 | 7.3e+04 | 1.25 |  | 16 |
| jpeg_q30 | fine-tuned | 0.733 | 2.09e+03 | 32.6 |  | 9.88e+06 | 0 | 7.3e+04 | 1.13 |  | 16 |
| jpeg_q50 | fine-tuned | 0.747 | 2.82e+03 | 44 |  | 9.88e+06 | 0 | 7.3e+04 | 1.1 |  | 16 |
| jpeg_q90 | frozen | 0.806 | 6.75e+03 | 105 |  | 9.88e+06 | 0 | 7.3e+04 | 1.27 |  | 16 |
| proposed_k16 |  | 0.71 | 16 | 0.25 | 1.06e+07 | 1.12e+05 | 1.31e+05 | 1.13e+05 | 0.681 | 3.17 | 0 |
| proposed_k64 |  | 0.727 | 64 | 1 | 1.07e+07 | 1.24e+05 | 2.29e+05 | 1.25e+05 | 0.712 | 3.25 | 0 |
| proposed_k256 |  | 0.762 | 256 | 4 | 1.11e+07 | 1.74e+05 | 6.22e+05 | 1.74e+05 | 0.801 | 3.33 | 0 |
| variable_rate_k16 |  | 0.688 | 16 | 0.25 | 1.11e+07 | 1.74e+05 | 6.22e+05 | 1.75e+05 |  | 4.23 | 3 |
| variable_rate_k32 |  | 0.708 | 32 | 0.5 | 1.11e+07 | 1.74e+05 | 6.22e+05 | 1.75e+05 |  | 4.23 | 3 |
| variable_rate_k64 |  | 0.725 | 64 | 1 | 1.11e+07 | 1.74e+05 | 6.22e+05 | 1.75e+05 |  | 4.23 | 3 |
| variable_rate_k128 |  | 0.731 | 128 | 2 | 1.11e+07 | 1.74e+05 | 6.22e+05 | 1.75e+05 |  | 4.23 | 3 |
| variable_rate_k256 |  | 0.733 | 256 | 4 | 1.11e+07 | 1.74e+05 | 6.22e+05 | 1.75e+05 |  | 4.23 | 3 |
| rule_based |  | 0.718 | 128 | 2 |  |  |  |  |  |  | 11 |
| fallback_confidence_from_rule |  | 0.718 | 128 | 2 |  |  |  |  |  |  | 11 |
| fallback_confidence_from_smallest |  | 0.711 | 197 | 3.08 |  |  |  |  |  |  | 12.8 |
| fallback_agreement_from_rule |  | 0.725 | 333 | 5.2 |  |  |  |  |  |  | 11.9 |
| fallback_agreement_from_smallest |  | 0.722 | 426 | 6.66 |  |  |  |  |  |  | 14.5 |
