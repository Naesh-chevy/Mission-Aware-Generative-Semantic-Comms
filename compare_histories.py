"""Compare the training histories of the same runs trained on two devices (here: CPU and a Colab GPU).

    python compare_histories.py <folder A with history csv files> <folder B with history csv files>

For every file name present in both folders it prints the final validation accuracy of each (mean over the k values for
the variable-rate runs, at 10 dB), the difference B - A, and the total training time, and writes results/device_comparison.csv.
Used on Dec 11 to check that moving training to Colab did not change the results: A = the CPU histories (kept outside the
repository, in ece627_cpu_backup), B = the Colab histories.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from semcom.utils import load_config, path_in


def main():
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    rows = []
    for path in sorted(glob.glob(os.path.join(a_dir, "variable_rate_*.csv"))):
        name = os.path.basename(path)
        other = os.path.join(b_dir, name)
        if not os.path.exists(other):
            continue
        a, b = pd.read_csv(path), pd.read_csv(other)
        if len(a) != int(a.epochs.iloc[0]) or len(b) != int(b.epochs.iloc[0]):
            continue                                              # an unfinished run
        rows.append(dict(run=name[:-4], acc_a=100 * a.val_acc.iloc[-1], acc_b=100 * b.val_acc.iloc[-1],
                         diff_b_minus_a=100 * (b.val_acc.iloc[-1] - a.val_acc.iloc[-1]),
                         train_min_a=a.train_time_s.sum() / 60, train_min_b=b.train_time_s.sum() / 60))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(path_in(load_config(), "results_dir"), "device_comparison.csv"), index=False)
    print(df.round(2).to_string(index=False))
    print(f"\nruns compared: {len(df)}   mean difference {df.diff_b_minus_a.mean():+.2f} points   "
          f"mean absolute difference {df.diff_b_minus_a.abs().mean():.2f}   "
          f"training time A {df.train_min_a.mean():.1f} min, B {df.train_min_b.mean():.1f} min per run")


if __name__ == "__main__":
    main()
