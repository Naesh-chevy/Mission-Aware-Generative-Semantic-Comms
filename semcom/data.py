"""CIFAR-10 loading.

Everything is kept in memory as uint8 tensors (50k x 3 x 32 x 32 = 150 MB) and converted to float in
[0,1] one batch at a time, so there is no DataLoader / worker overhead.

Dataset: CIFAR-10, Krizhevsky & Hinton 2009, downloaded with torchvision.datasets.CIFAR10.
"""
import numpy as np
import torch
from torchvision import datasets


def load_cifar10(data_dir, val_size=5000, seed=0):
    """Return dict of uint8 image tensors (N,3,32,32) and int64 labels.

    train/val are a fixed random split of the official 50k training set; test is the official 10k
    test set.  The test split is for scoring only (evaluate.py, run_controller.py); nothing is tuned on it.
    """
    tr = datasets.CIFAR10(data_dir, train=True, download=True)
    te = datasets.CIFAR10(data_dir, train=False, download=True)

    def to_t(ds):
        x = torch.from_numpy(np.ascontiguousarray(ds.data)).permute(0, 3, 1, 2).contiguous()  # NHWC->NCHW
        y = torch.tensor(ds.targets, dtype=torch.long)
        return x, y

    x_tr, y_tr = to_t(tr)
    x_te, y_te = to_t(te)
    perm = torch.randperm(len(x_tr), generator=torch.Generator().manual_seed(seed))
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    return {
        "x_train": x_tr[train_idx], "y_train": y_tr[train_idx],
        "x_val": x_tr[val_idx], "y_val": y_tr[val_idx],
        "x_test": x_te, "y_test": y_te,
    }


def augment(x):
    """Random horizontal flip + random 4-pixel-padded crop, done per sample on a float batch."""
    b = x.shape[0]
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    dx = torch.randint(0, 9, (b,)).tolist()
    dy = torch.randint(0, 9, (b,)).tolist()
    return torch.stack([xp[i, :, dy[i]:dy[i] + 32, dx[i]:dx[i] + 32] for i in range(b)])


def batches(x, y, batch_size, device, shuffle=False, aug=False, drop_last=False):
    """Yield (float images in [0,1], labels) batches on `device`."""
    n = len(x)
    order = torch.randperm(n) if shuffle else torch.arange(n)
    stop = n - batch_size + 1 if drop_last else n
    for i in range(0, stop, batch_size):
        idx = order[i:i + batch_size]
        xb = x[idx].to(device).float() / 255.0
        if aug:
            xb = augment(xb)
        yield xb, y[idx].to(device)
