"""Unit tests for cortexlab_fusi_utils.io.behavior module."""

import numpy as np
import pytest
from scipy.io import savemat

from cortexlab_fusi_utils.io.behavior import load_wheel_velocity


@pytest.fixture
def create_test_files(tmp_path):
    """Create test Timeline.mat and rotary encoder files."""
    timeline_path = tmp_path / "Timeline.mat"
    rotary_path = tmp_path / "rotaryEncoder.raw.npy"

    # Create Timeline with 10 seconds at 1 kHz sampling.
    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)
    mock_timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.zeros((10000, 1), dtype=np.float64),
            "hw": {"inputs": [{"name": "neuralFrames", "arrayColumn": 1}]},
        }
    }
    savemat(timeline_path, mock_timeline_data)

    # Create rotary encoder data (simulating constant motion).
    # Position increases linearly (constant velocity).
    positions = np.arange(0, 10000, dtype=np.float64)
    rotary_data = np.column_stack([positions, np.zeros(10000)])
    np.save(rotary_path, rotary_data)

    return timeline_path, rotary_path


def test_load_wheel_velocity_basic(create_test_files):
    """Basic test of wheel velocity loading."""
    timeline_path, rotary_path = create_test_files

    # Create target times every second (10 time points).
    target_times = np.arange(0.5, 10, 1.0)

    velocity = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=20.0,
        ticks_per_cycle=4096,
        gaussian_smooth=False,
    )

    assert len(velocity) == len(target_times)
    assert velocity.dtype == np.float64
    # Velocity should be positive (since position increases).
    assert np.all(velocity >= 0)


def test_load_wheel_velocity_with_smoothing(create_test_files):
    """Test wheel velocity with Gaussian smoothing."""
    timeline_path, rotary_path = create_test_files

    target_times = np.arange(0.5, 10, 1.0)

    velocity = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=20.0,
        ticks_per_cycle=4096,
        gaussian_smooth=True,
        smooth_width_sec=0.03,
    )

    assert len(velocity) == len(target_times)
    assert velocity.dtype == np.float64


def test_load_wheel_velocity_missing_rotary_file(create_test_files):
    """Missing rotary encoder file raises FileNotFoundError."""
    timeline_path, _ = create_test_files

    with pytest.raises(FileNotFoundError, match="Wheel position file not found"):
        load_wheel_velocity(
            rotary_encoder_path="nonexistent.npy",
            timeline_path=timeline_path,
            target_times=np.array([1.0, 2.0, 3.0]),
        )


def test_load_wheel_velocity_missing_timeline_file(tmp_path):
    """Missing Timeline file raises ValueError."""
    rotary_path = tmp_path / "rotaryEncoder.raw.npy"
    rotary_data = np.column_stack([np.arange(1000), np.zeros(1000)])
    np.save(rotary_path, rotary_data)

    with pytest.raises(ValueError, match="timeline_path argument must be a valid file path"):
        load_wheel_velocity(
            rotary_encoder_path=rotary_path,
            timeline_path=tmp_path / "nonexistent.mat",
            target_times=np.array([1.0, 2.0, 3.0]),
        )


def test_load_wheel_velocity_artifact_removal(tmp_path):
    """Test that artifacts in rotary encoder data are removed."""
    timeline_path = tmp_path / "Timeline.mat"
    rotary_path = tmp_path / "rotaryEncoder.raw.npy"

    # Create Timeline.
    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)
    mock_timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.zeros((10000, 1), dtype=np.float64),
            "hw": {"inputs": [{"name": "neuralFrames", "arrayColumn": 1}]},
        }
    }
    savemat(timeline_path, mock_timeline_data)

    # Create rotary data with artifacts (large jumps and values > 1e8).
    positions = np.arange(0, 10000, dtype=np.float64)
    positions[5000] = 2e8  # Value > 1e8 should be set to 0.
    positions[7000] += 2000  # Large jump should be interpolated.
    rotary_data = np.column_stack([positions, np.zeros(10000)])
    np.save(rotary_path, rotary_data)

    target_times = np.arange(0.5, 10, 1.0)

    velocity = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=20.0,
        ticks_per_cycle=4096,
        gaussian_smooth=False,
    )

    # Function should run without errors and produce valid output.
    assert len(velocity) == len(target_times)
    assert not np.any(np.isnan(velocity))
    assert not np.any(np.isinf(velocity))
