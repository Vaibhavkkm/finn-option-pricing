"""Tests for shared device/seed utilities."""

import numpy as np
import torch

from src.utils import count_parameters, get_device, set_seed


def test_get_device_returns_torch_device():
    assert isinstance(get_device(), torch.device)


def test_get_device_honours_explicit_preference():
    assert get_device("cpu") == torch.device("cpu")


def test_set_seed_makes_torch_and_numpy_reproducible():
    set_seed(99)
    a_t, a_n = torch.randn(5), np.random.rand(5)
    set_seed(99)
    b_t, b_n = torch.randn(5), np.random.rand(5)
    assert torch.equal(a_t, b_t)
    np.testing.assert_array_equal(a_n, b_n)


def test_count_parameters_counts_only_trainable():
    net = torch.nn.Linear(3, 4)  # 3*4 weights + 4 biases = 16
    assert count_parameters(net) == 16
    for p in net.parameters():
        p.requires_grad_(False)
    assert count_parameters(net) == 0
