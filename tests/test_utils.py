"""Checks for the helpers: MAC counter matches hand calculation, seeding is reproducible."""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from semcom.utils import count_macs, load_config, set_seed  # noqa: E402


def test_conv_macs():
    m = nn.Conv2d(3, 8, 3, padding=1)
    # 32*32 outputs * 8 channels * (3 in-ch * 3*3 kernel)
    assert count_macs(m, torch.zeros(1, 3, 32, 32)) == 32 * 32 * 8 * 3 * 9


def test_convT_macs():
    m = nn.ConvTranspose2d(8, 4, 4, stride=2, padding=1)       # 16x16 -> 32x32
    # each of the 16*16*8 input values touches 4 out-ch * 4*4 kernel weights
    assert count_macs(m, torch.zeros(1, 8, 16, 16)) == 16 * 16 * 8 * 4 * 16


def test_linear_macs():
    assert count_macs(nn.Linear(10, 5), torch.zeros(1, 10)) == 50


def test_seed_reproducible():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    b = torch.randn(5)
    assert torch.equal(a, b)


def test_config_loads():
    cfg = load_config()
    assert cfg["source_size"] == 3 * 32 * 32


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
