"""Unit tests for cortexlab_fusi_utils.behavior.whisking module."""

import numpy as np

from cortexlab_fusi_utils.behavior.whisking import compute_whisking


def test_compute_whisking_basic():
    """Basic test of whisking computation."""
    motion_svd = np.random.randn(100)

    whisking = compute_whisking(motion_svd, wheel_velocity=None, verify_sign=False)

    assert len(whisking) == len(motion_svd)
    assert whisking.dtype == np.float64
    assert np.all(whisking >= 0)
    assert np.all(whisking <= 1)


def test_compute_whisking_2d_input():
    """Whisking handles 2D motion SVD input and uses first component."""
    motion_svd = np.random.randn(100, 5)

    whisking = compute_whisking(motion_svd, wheel_velocity=None, verify_sign=False)

    assert len(whisking) == len(motion_svd)
    assert whisking.dtype == np.float64


def test_compute_whisking_with_wheel_verification():
    """Whisking with wheel velocity sign verification."""
    motion_svd = np.random.randn(100)
    wheel_velocity = np.abs(np.random.randn(100))

    whisking = compute_whisking(
        motion_svd, wheel_velocity=wheel_velocity, verify_sign=True
    )

    assert len(whisking) == len(motion_svd)
    assert np.all(whisking >= 0)
    assert np.all(whisking <= 1)


def test_compute_whisking_normalized_range():
    """Whisking output is normalized to [0, 1]."""
    motion_svd = np.random.randn(100) * 10  # Large values.

    whisking = compute_whisking(motion_svd, verify_sign=False)

    assert np.min(whisking) >= 0
    assert np.max(whisking) <= 1
