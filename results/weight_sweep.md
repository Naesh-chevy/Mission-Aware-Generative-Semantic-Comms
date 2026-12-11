| tag | setting | lambda_rec | beta_kl | epochs_done | epochs_planned | val_acc_mean_k | val_acc_k16 | val_acc_k256 |
|---|---|---|---|---|---|---|---|---|
| no-rec | lambda = 0 (task loss only) | 0.0 | 0.0001 | 10 | 10 | 72.7 | 70.4 | 74.7 |
| lam1 | lambda = 1 | 1.0 | 0.0001 | 10 | 10 | 72.1 | 70.0 | 73.7 |
| base | base: lambda = 10, beta = 1e-4 | 10.0 | 0.0001 | 10 | 10 | 71.2 | 69.2 | 72.4 |
| lam30 | lambda = 30 | 30.0 | 0.0001 | 10 | 10 | 68.1 | 65.0 | 69.8 |
| beta1e-3 | beta = 1e-3 | 10.0 | 0.001 | 10 | 10 | 70.8 | 68.1 | 72.2 |
| beta1e-2 | beta = 1e-2 | 10.0 | 0.01 | 10 | 10 | 55.3 | 52.2 | 57.4 |
| deterministic | no sampling, beta = 0 | 10.0 | 0.0 | 10 | 10 | 72.2 | 69.5 | 73.9 |
