"""Posterior-predictive risk and severity calculations."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def gaussian_deficiency_risk(
    mean: np.ndarray | float,
    std: np.ndarray | float,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return P(Y < threshold) and E[max(threshold - Y, 0)]."""
    mean_array = np.asarray(mean, dtype=float)
    std_array = np.maximum(np.asarray(std, dtype=float), 1e-6)
    z = (threshold - mean_array) / std_array
    probability = ndtr(z)
    density = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    expected_shortfall = (threshold - mean_array) * probability + std_array * density
    return np.clip(probability, 1e-6, 1 - 1e-6), np.maximum(expected_shortfall, 0.0)


def posterior_samples(
    mean: np.ndarray | float,
    std: np.ndarray | float,
    draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    return rng.normal(np.asarray(mean)[..., None], np.asarray(std)[..., None], size=np.asarray(mean).shape + (draws,))
