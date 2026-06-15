# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Shared utilities for device selection and reproducible seeding.

Centralising these removes the device-selection logic that was previously
copy-pasted across the training and model modules, and gives every entry point
a single, well-documented way to make a run deterministic.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
import torch


def get_device(prefer: Optional[str] = None) -> torch.device:
    """
    Select the best available compute device.

    Priority (when ``prefer`` is None): CUDA → Apple Silicon (MPS) → CPU.

    Parameters:
        prefer: force a specific device string (e.g. ``"cpu"``, ``"cuda"``,
            ``"mps"``). When given, it is returned verbatim as a
            :class:`torch.device` with no availability check, which is useful
            for tests and for pinning CPU execution.

    Returns:
        The selected :class:`torch.device`.
    """
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """
    Seed every RNG that the library touches so runs are reproducible.

    Seeds Python's :mod:`random`, NumPy's global generator, and the (CPU and
    CUDA) PyTorch generators. Note that some PyTorch/MPS kernels remain
    non-deterministic even after seeding; this seeds everything that *can* be
    controlled.

    Parameters:
        seed: the integer seed to apply.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    """Return the number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
