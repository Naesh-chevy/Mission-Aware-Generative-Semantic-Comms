"""The variable-rate system: power, noise level, truncation and the method / checkpoint plumbing."""
import numpy as np
import pytest
import torch

from semcom.methods import VariableRateMethod, load_variable_rate
from semcom.models import VariableRateSystem
from train_proposed import proposed_loss

KS = [16, 32, 64, 128, 256]


@pytest.fixture
def system():
    torch.manual_seed(0)
    return VariableRateSystem(k_max=256, hidden=8).eval()


@pytest.fixture
def images():
    torch.manual_seed(1)
    return torch.rand(16, 3, 32, 32)


@pytest.mark.parametrize("k", KS)
def test_sent_numbers_have_unit_power_and_the_rest_are_zero(system, images, k):
    with torch.no_grad():
        r = system.receive(images, 100.0, k)                    # 100 dB: the noise is negligible
    assert r.shape == (16, 257)
    power = r[:, :k].pow(2).mean(dim=1)
    assert torch.allclose(power, torch.ones(16), atol=1e-3)     # power 1 over the k SENT numbers, at every k
    assert torch.count_nonzero(r[:, k:256]) == 0                # numbers that were not sent are exactly zero
    assert torch.allclose(r[:, 256], torch.full((16,), k / 256))


@pytest.mark.parametrize("k", KS)
def test_noise_level_is_the_same_at_every_k(system, images, k):
    """SNR must mean the same thing at every k: at 0 dB the added noise has standard deviation 1."""
    with torch.no_grad():
        torch.manual_seed(2)
        noisy = system.receive(images, 0.0, k)[:, :k]
        clean = system.receive(images, 100.0, k)[:, :k]
    noise = noisy - clean
    assert noise.std().item() == pytest.approx(1.0, abs=0.12)


def test_numbers_beyond_k_have_no_influence(system, images):
    """What the receiver sees for k = 16 must not depend on encoder outputs 16 and above."""
    with torch.no_grad():
        torch.manual_seed(5)                                   # same channel noise for both calls
        before = system.receive(images, 100.0, 16)
        system.enc.fc.weight[16:] = 0                          # destroy every encoder output after the first 16
        system.enc.fc.bias[16:] = 0
        torch.manual_seed(5)
        after = system.receive(images, 100.0, 16)
    assert torch.allclose(before, after, atol=1e-5)


def test_k_must_be_in_range(system, images):
    with pytest.raises(AssertionError):
        system.receive(images, 10.0, 257)
    with pytest.raises(AssertionError):
        system.receive(images, 10.0, 0)


def test_training_and_inference_paths(system, images):
    labels = torch.arange(16) % 10
    p = dict(lambda_rec=10.0, beta_kl=0.01, mu_rate=0.1, k_max=256)
    loss, parts = proposed_loss(system(images, 10.0, 64), images, labels, 64, p)
    assert parts["rate"] == pytest.approx(64 / 256)
    assert sum(v for key, v in parts.items() if key.startswith("w_")) == pytest.approx(loss.item(), rel=1e-5)
    loss.backward()                                            # gradients reach the encoder through the channel
    assert system.enc.fc.weight.grad is not None
    assert system.predict_logits(images, 10.0, 64).shape == (16, 10)


def test_method_reports_k_symbols_and_checkpoint_roundtrips(system, images, tmp_path):
    path = tmp_path / "variable_rate_base_seed0.pt"
    torch.save({"state_dict": system.state_dict(), "k_max": 256, "hidden": 8}, path)
    loaded = load_variable_rate(path)
    method = VariableRateMethod(64, loaded, "cpu")
    logits, symbols = method.predict(images, 10.0)
    assert logits.shape == (16, 10) and np.all(symbols == 64)
    assert method.name == "variable_rate_k64" and method.family == "variable_rate"
    macs = method.macs()
    assert macs["tx"] > 0 and macs["rx"] > 0
    torch.manual_seed(3)
    a = system.predict_logits(images, 10.0, 64)
    torch.manual_seed(3)
    b = loaded.predict_logits(images, 10.0, 64)
    assert torch.allclose(a, b, atol=1e-6)                     # the loaded model behaves like the one that was saved


# ------------------------------------------------------------------ ablation switches (task A6) and class weights (A7)
def test_receiver_without_snr_input_ignores_the_snr():
    from semcom.models import ProposedReceiver
    torch.manual_seed(0)
    rx = ProposedReceiver(8, hidden=4, use_snr=False).eval()
    y = torch.randn(5, 8)
    assert torch.equal(rx.infer(y, 0.0), rx.infer(y, 20.0))
    rx_on = ProposedReceiver(8, hidden=4, use_snr=True).eval()
    assert not torch.equal(rx_on.infer(y, 0.0), rx_on.infer(y, 20.0))


def test_deterministic_receiver_does_not_sample():
    from semcom.models import ProposedReceiver
    torch.manual_seed(0)
    y = torch.randn(5, 8)
    det = ProposedReceiver(8, hidden=4, deterministic=True)
    assert torch.equal(det(y, 5.0)[0], det(y, 5.0)[0])
    sampled = ProposedReceiver(8, hidden=4)
    assert not torch.equal(sampled(y, 5.0)[0], sampled(y, 5.0)[0])


def test_class_weights_change_the_task_loss_only_when_given():
    from train_proposed import proposed_loss
    torch.manual_seed(0)
    logits = torch.randn(6, 10)
    out = (logits, torch.rand(6, 3, 32, 32), torch.zeros(6, 4), torch.zeros(6, 4))
    xb, yb = torch.rand(6, 3, 32, 32), torch.tensor([0, 1, 1, 2, 9, 9])
    p = dict(lambda_rec=10.0, beta_kl=1e-4, mu_rate=0.1, k_max=256)
    _, plain = proposed_loss(out, xb, yb, 16, p)
    cw = torch.ones(10)
    _, same = proposed_loss(out, xb, yb, 16, {**p, "class_weight": cw})
    assert same["task"] == pytest.approx(plain["task"])
    cw[[1, 9]] = 5.0
    _, heavy = proposed_loss(out, xb, yb, 16, {**p, "class_weight": cw})
    assert heavy["task"] > plain["task"]


def test_ablation_flags_survive_a_checkpoint(tmp_path):
    from semcom.methods import load_variable_rate
    s = VariableRateSystem(k_max=16, hidden=4, use_snr=False, deterministic=True)
    path = tmp_path / "a.pt"
    torch.save({"state_dict": s.state_dict(), "k_max": 16, "hidden": 4, "use_snr": False, "deterministic": True}, path)
    back = load_variable_rate(str(path))
    assert back.rx.use_snr is False and back.rx.deterministic is True
