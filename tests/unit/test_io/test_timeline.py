"""Unit tests for cortexlab_fusi_utils.io.timeline module."""

import numpy as np
import pytest

from cortexlab_fusi_utils.io.timeline import load_iq_block_times, load_timeline_data


@pytest.fixture
def mock_timeline_data():
    """Create mock Timeline.mat data structure matching real files."""
    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)  # 10 seconds at 1 kHz
    return {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.zeros((10000, 1), dtype=np.float64),
            "hw": {
                "inputs": [
                    {"name": "neuralFrames", "arrayColumn": 1},
                ]
            },
        }
    }


@pytest.fixture
def create_mock_files(tmp_path, mock_timeline_data):
    """Create mock Timeline.mat file with neuralFrames in rawDAQData."""
    from scipy.io import savemat

    timeline_path = tmp_path / "Timeline.mat"

    def set_neural_frames(signal):
        timeline_data = mock_timeline_data.copy()
        timeline_data["Timeline"]["rawDAQData"] = signal.reshape(-1, 1)
        savemat(timeline_path, timeline_data)

    return timeline_path, set_neural_frames


def test_load_iq_block_times_normal_case(create_mock_files):
    """Normal case with multiple TTL pulses."""
    timeline_path, set_neural_frames = create_mock_files

    # Create TTL signal: pulses at samples 1000, 2000, 3000.
    signal = np.zeros(10000, dtype=float)
    signal[1000:2000] = 1.0
    signal[3000:4000] = 1.0
    signal[5000:6000] = 1.0
    set_neural_frames(signal)

    block_times = load_iq_block_times(timeline_path)

    assert len(block_times) == 3
    assert np.allclose(block_times, [1.0, 3.0, 5.0], atol=0.01)


def test_load_iq_block_times_single_pulse(create_mock_files):
    """Single TTL pulse."""
    timeline_path, set_neural_frames = create_mock_files

    # Single pulse at sample 1000.
    signal = np.zeros(10000, dtype=float)
    signal[1000:2000] = 1.0
    set_neural_frames(signal)

    block_times = load_iq_block_times(timeline_path)

    assert len(block_times) == 1
    assert np.allclose(block_times, [1.0], atol=0.01)


def test_load_iq_block_times_single_sample_noise(create_mock_files):
    """Multiple pulses with single-sample noise that should be filtered out."""
    timeline_path, set_neural_frames = create_mock_files

    # Real pulses at 1000-2000 and 3000-4000, single-sample noise at 2500 and 4500.
    signal = np.zeros(10000, dtype=float)
    signal[1000:2000] = 1.0
    signal[3000:4000] = 1.0
    signal[2500] = 1.0
    signal[4500] = 1.0
    set_neural_frames(signal)

    block_times = load_iq_block_times(timeline_path)

    # Only two real pulses should be detected.
    assert len(block_times) == 2
    assert np.allclose(block_times, [1.0, 3.0], atol=0.01)


def test_load_iq_block_times_signal_starts_high(create_mock_files):
    """Signal starts high (offset before first onset)."""
    timeline_path, set_neural_frames = create_mock_files

    # Signal starts high, pulses at 1000-2000 and 3000-4000.
    signal = np.ones(10000, dtype=float)
    signal[1000:2000] = 0.0  # First offset.
    signal[2000:3000] = 1.0  # First onset at 2000.
    signal[3000:4000] = 0.0  # Second offset.
    signal[4000:5000] = 1.0  # Second onset at 4000.
    set_neural_frames(signal)

    block_times = load_iq_block_times(timeline_path)

    # Should detect onsets at 2.0 and 4.0 (not the initial high state).
    assert len(block_times) == 2
    assert np.allclose(block_times, [2.0, 4.0], atol=0.01)


def test_load_iq_block_times_missing_timeline_file(tmp_path):
    """Missing Timeline.mat raises ValueError."""
    timeline_path = tmp_path / "Timeline.mat"

    with pytest.raises(
        ValueError, match="timeline_path argument must be a valid file path"
    ):
        load_iq_block_times(timeline_path)


def test_load_iq_block_times_no_pulses(create_mock_files):
    """No TTL pulses (all zeros)."""
    timeline_path, set_neural_frames = create_mock_files

    # No pulses - all zeros.
    signal = np.zeros(10000, dtype=float)
    set_neural_frames(signal)

    block_times = load_iq_block_times(timeline_path)

    # Should return empty array when no pulses detected.
    assert len(block_times) == 0


def test_load_iq_block_times_missing_neural_frames_channel(tmp_path):
    """Missing neuralFrames channel in Timeline data raises ValueError."""
    from scipy.io import savemat

    timeline_path = tmp_path / "Timeline.mat"

    # Timeline data without neuralFrames channel.
    mock_timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": np.arange(0, 10, 0.001, dtype=np.float64),
            "rawDAQData": np.zeros((10000, 1), dtype=np.float64),
            "hw": {
                "inputs": [
                    {"name": "otherChannel", "arrayColumn": 1},
                ]
            },
        }
    }
    savemat(timeline_path, mock_timeline_data)

    with pytest.raises(ValueError, match="Could not find 'neuralFrames' channel"):
        load_iq_block_times(timeline_path)


def test_load_timeline_data(create_mock_files):
    """Load Timeline data from Timeline.mat."""
    timeline_path, _ = create_mock_files

    # Create a simple Timeline file.
    from scipy.io import savemat

    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)
    daq_data = np.zeros((10000, 1), dtype=np.float64)
    mock_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": daq_data,
            "hw": {"inputs": [{"name": "neuralFrames", "arrayColumn": 1}]},
        }
    }
    savemat(timeline_path, mock_data)

    timeline_data = load_timeline_data(timeline_path)

    # Check that it returns a dictionary with the correct keys.
    assert "timestamps" in timeline_data
    assert "input_channels" in timeline_data
    assert "daq_data" in timeline_data

    # Check timestamps.
    assert len(timeline_data["timestamps"]) == 10000
    assert np.allclose(timeline_data["timestamps"], timestamps)
    assert np.allclose(np.diff(timeline_data["timestamps"]), 0.001, atol=1e-6)

    # Check input channels.
    assert isinstance(timeline_data["input_channels"], (list, dict))

    # Check DAQ data (shape may be squeezed by scipy.io.loadmat).
    assert timeline_data["daq_data"].ndim in [1, 2]
    assert len(timeline_data["daq_data"]) == len(daq_data)


def test_load_timeline_data_missing_file(tmp_path):
    """Missing Timeline.mat raises ValueError."""
    timeline_path = tmp_path / "Timeline.mat"

    with pytest.raises(
        ValueError, match="timeline_path argument must be a valid file path"
    ):
        load_timeline_data(timeline_path)
