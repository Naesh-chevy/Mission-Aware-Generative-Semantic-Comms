"""Reliability and fidelity metrics (task B4)."""
import numpy as np
import pytest
import torch

from semcom.metrics import (accuracy_at_coverage, confidence_and_prediction, confident_wrong_rate,
                            expected_calibration_error, feature_cosine, psnr, ssim)
from semcom.models import Classifier


def test_ece_zero_when_confidence_equals_accuracy():
    rng = np.random.default_rng(0)
    conf = np.repeat([0.25, 0.55, 0.85], 20_000)
    correct = rng.random(len(conf)) < conf
    assert expected_calibration_error(conf, correct) == pytest.approx(0.0, abs=0.01)


def test_ece_of_overconfident_model():
    conf = np.full(1000, 0.95)
    correct = np.arange(1000) < 600          # 60 % correct at 95 % confidence
    assert expected_calibration_error(conf, correct) == pytest.approx(0.35)


def test_coverage_and_confident_wrong():
    conf = np.array([0.99, 0.95, 0.6, 0.3])
    correct = np.array([True, False, True, False])
    assert accuracy_at_coverage(conf, correct, 0.25) == 1.0
    assert accuracy_at_coverage(conf, correct, 1.0) == 0.5
    assert confident_wrong_rate(conf, correct, 0.9) == 0.25


def test_confidence_and_prediction():
    conf, pred = confidence_and_prediction(torch.tensor([[0.0, 0.0], [5.0, 0.0]]))
    assert np.allclose(conf, [0.5, 1 / (1 + np.exp(-5))]) and list(pred) == [0, 0]


def test_psnr_and_ssim_of_identical_and_noisy_images():
    torch.manual_seed(0)
    x = torch.rand(3, 3, 32, 32)
    assert np.allclose(ssim(x, x), 1.0, atol=1e-5)
    noisy = (x + 0.1 * torch.randn_like(x)).clamp(0, 1)
    assert np.all(ssim(x, noisy) < 0.95)
    mse = (x - noisy).pow(2).mean(dim=(1, 2, 3))
    assert np.allclose(psnr(x, noisy), (10 * torch.log10(1 / mse)).numpy(), atol=1e-4)


def test_feature_cosine_is_one_for_same_image():
    torch.manual_seed(0)
    clf = Classifier(8).eval()
    x = torch.rand(2, 3, 32, 32)
    assert np.allclose(feature_cosine(clf, x, x), 1.0, atol=1e-5)
