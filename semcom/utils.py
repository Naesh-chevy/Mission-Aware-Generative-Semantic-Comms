"""Small helpers shared by all scripts: config loading, seeding, device, MAC counting."""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    """Read config.yaml (default: the one at the repo root)."""
    path = path or os.path.join(ROOT, "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def base_parser(description):
    """Argument parser every script starts from: --config and --epochs."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--epochs", type=int, default=None, help="override epochs from config (smoke tests)")
    return p


def set_seed(seed):
    """Fix every RNG we use so a rerun gives the same numbers on the same device."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def path_in(cfg, key, *parts):
    """Absolute path under one of the config 'paths' folders (created if missing)."""
    d = os.path.join(ROOT, cfg["paths"][key])
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, *parts)


@torch.no_grad()
def count_macs(module, *example_inputs, fn=None):
    """Multiply-accumulates for ONE forward pass of `module` on the given example input(s).

    `fn` (optional) is the callable actually run instead of module.forward, e.g. a method that uses only
    part of the module (inference path without the optional decoder).  Layers that are not executed
    are not counted.

    Counts Conv2d, ConvTranspose2d and Linear layers (these dominate; BatchNorm, activations and
    pooling are ignored).  Used as a hardware-independent energy proxy.  Pass inputs with batch
    size 1 so the number is per sample.
    """
    total = [0]
    hooks = []

    def conv_hook(m, inp, out):
        # every output element needs (in_ch/groups * kh * kw) MACs
        total[0] += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def convT_hook(m, inp, out):
        # every INPUT element is multiplied by (out_ch/groups * kh * kw) weights
        total[0] += inp[0].numel() * (m.out_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def linear_hook(m, inp, out):
        total[0] += out.numel() * m.in_features

    for m in module.modules():
        if isinstance(m, nn.ConvTranspose2d):   # check before Conv2d (not a subclass, but be explicit)
            hooks.append(m.register_forward_hook(convT_hook))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    was_training = module.training
    dev = next(module.parameters()).device                       # run on the model's device (cpu or cuda)
    example_inputs = [t.to(dev) if torch.is_tensor(t) else t for t in example_inputs]
    module.eval()
    (fn or module)(*example_inputs)
    module.train(was_training)
    for h in hooks:
        h.remove()
    return total[0]
