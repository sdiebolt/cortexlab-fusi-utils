"""Unit tests for cortexlab_fusi_utils.behavior.eye module."""

import numpy as np
import pytest

from cortexlab_fusi_utils.behavior.eye import compute_eye_movement


def test_compute_eye_movement_basic():
    """Basic test of eye movement computation."""
    # Create simple position data: circle motion.
    t = np.linspace(0, 2 * np.pi, 100)
    eye_pos = np.column_stack([np.cos(t), np.sin(t)])
    dt = 0.1

    eye_mvt = compute_eye_movement(eye_pos, dt)

    assert len(eye_mvt) == len(eye_pos)
    assert eye_mvt.dtype == np.float64
    assert eye_mvt[0] == 0  # First value should be 0.
    assert np.all(eye_mvt[1:] >= 0)  # Speed should be non-negative.


def test_compute_eye_movement_stationary():
    """Eye movement for stationary eye should be zero."""
    eye_pos = np.column_stack([np.ones(100) * 50, np.ones(100) * 50])
    dt = 0.1

    eye_mvt = compute_eye_movement(eye_pos, dt)

    assert np.allclose(eye_mvt, 0, atol=1e-10)


def test_compute_eye_movement_invalid_shape():
    """Invalid eye position shape raises ValueError."""
    eye_pos = np.ones(100)  # 1D instead of 2D.

    with pytest.raises(ValueError, match="eye_position must be"):
        compute_eye_movement(eye_pos, 0.1)


def test_compute_eye_movement_with_nans():
    """Eye movement handles NaN values."""
    eye_pos = np.column_stack([np.ones(100), np.ones(100)])
    eye_pos[50, 0] = np.nan
    dt = 0.1

    eye_mvt = compute_eye_movement(eye_pos, dt)

    assert len(eye_mvt) == len(eye_pos)
    # Movement around NaN position will be NaN.
    assert np.isnan(eye_mvt[50]) or np.isnan(eye_mvt[51])
