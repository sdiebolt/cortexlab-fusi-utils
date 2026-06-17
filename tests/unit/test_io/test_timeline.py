"""Unit tests for cortexlab_fusi_utils.io.timeline module."""

import numpy as np
import pandas as pd
import pytest

from cortexlab_fusi_utils.io.timeline import (
    load_camera_frame_times,
    load_iq_block_times,
    load_photodiode_transitions,
    load_timeline_data,
)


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


def test_load_photodiode_transitions(tmp_path):
    """Photodiode onset and offset transitions are extracted from Timeline."""
    from scipy.io import savemat

    timeline_path = tmp_path / "Timeline.mat"
    timestamps = np.arange(0, 10, 0.001, dtype=float)
    photodiode = np.zeros_like(timestamps)
    photodiode[1100:1500] = 2.0
    photodiode[3100:3600] = 2.0

    savemat(
        timeline_path,
        {
            "Timeline": {
                "rawDAQTimestamps": timestamps,
                "rawDAQData": photodiode.reshape(-1, 1),
                "hw": {"inputs": [{"name": "photoDiode", "arrayColumn": 1}]},
            }
        },
    )

    transitions = load_photodiode_transitions(timeline_path)

    assert isinstance(transitions, pd.DataFrame)
    assert np.allclose(
        transitions.loc[transitions["event_type"] == "onset", "time"],
        [1.1, 3.1],
        atol=0.001,
    )
    assert np.allclose(
        transitions.loc[transitions["event_type"] == "offset", "time"],
        [1.5, 3.6],
        atol=0.001,
    )


@pytest.fixture
def create_camera_test_files(tmp_path):
    """Create mock camera files for testing load_camera_frame_times."""
    import av
    from scipy.io import savemat

    session_path = tmp_path / "session"
    session_path.mkdir()

    camera_name = "eyeCamRight"

    # Create Timeline with camSync signal.
    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)  # 10 seconds at 1 kHz

    # Create camSync signal with dips at start and end.
    cam_sync = np.ones(10000, dtype=float)
    cam_sync[1000:1010] = -2.0  # Start dip at 1 second
    cam_sync[9000:9010] = -2.0  # End dip at 9 seconds

    timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": cam_sync.reshape(-1, 1),
            "hw": {
                "inputs": [
                    {"name": "camSync", "arrayColumn": 1},
                ]
            },
        }
    }
    timeline_path = tmp_path / "Timeline.mat"
    savemat(timeline_path, timeline_data)

    # Create frame_times MAT file with frameTime data.
    # Assume 30 fps, so frames are at 0, 1/30, 2/30, ..., 29/30 seconds.
    frame_times = np.arange(30) / 30.0
    frame_times_data = {
        "softData": {
            "frameTime": frame_times,
        }
    }
    frame_times_path = session_path / f"test_session_{camera_name}_frameTimes.mat"
    savemat(frame_times_path, frame_times_data)

    # Create .mj2 video file with blackout at frame 5.
    video_path = session_path / f"test_session_{camera_name}.mj2"

    # Use PyAV with mov container and jpeg2000 codec. MOV with jpeg2000 creates
    # MJ2-compatible files.
    container = av.open(str(video_path), mode="w", format="mov")
    video_stream: av.video.stream.VideoStream = container.add_stream(
        "jpeg2000", rate=30
    )  # type: ignore[assignment]
    video_stream.width = 100
    video_stream.height = 100
    video_stream.pix_fmt = "gray"  # Match production format (grayscale)

    for i in range(30):
        if i < 5:
            # Bright frames before blackout.
            frame_data = np.ones((100, 100), dtype=np.uint8) * 200
        elif i == 5:
            # Blackout frame.
            frame_data = np.zeros((100, 100), dtype=np.uint8)
        else:
            # Normal frames after blackout.
            frame_data = np.ones((100, 100), dtype=np.uint8) * 100

        frame = av.VideoFrame.from_ndarray(frame_data, format="gray")
        for packet in video_stream.encode(frame):
            container.mux(packet)

    # Flush stream.
    for packet in video_stream.encode():
        container.mux(packet)

    container.close()

    return frame_times_path, video_path, timeline_path


def test_load_camera_frame_times_basic(create_camera_test_files):
    """Basic test of camera frame time loading and synchronization."""
    frame_times_path, video_path, timeline_path = create_camera_test_files

    aligned_times = load_camera_frame_times(frame_times_path, video_path, timeline_path)

    # Should have 30 frames.
    assert len(aligned_times) == 30
    assert np.issubdtype(aligned_times.dtype, np.floating)

    # First frame should be synchronized to Timeline start (1 second).
    # Frame 5 (blackout) aligns with Timeline start at 1.0 seconds.
    # So frame 0 should be at approximately 1.0 - 5/30 seconds.
    expected_start = 1.0 - (5 / 30)
    assert np.allclose(aligned_times[0], expected_start, atol=0.05)




def test_load_camera_frame_times_missing_frame_times_file(tmp_path):
    """Missing frame times file raises ValueError."""
    from scipy.io import savemat

    # Create Timeline.
    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)
    timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.ones((10000, 1), dtype=np.float64),
            "hw": {"inputs": [{"name": "camSync", "arrayColumn": 1}]},
        }
    }
    timeline_path = tmp_path / "Timeline.mat"
    savemat(timeline_path, timeline_data)

    # Create a dummy video file.
    import av

    video_path = tmp_path / "test.mj2"
    container = av.open(str(video_path), mode="w", format="mov")
    video_stream: av.video.stream.VideoStream = container.add_stream(
        "jpeg2000", rate=30
    )  # type: ignore[assignment]
    video_stream.width = 100
    video_stream.height = 100
    video_stream.pix_fmt = "gray"

    for i in range(10):
        frame_data = np.ones((100, 100), dtype=np.uint8) * 100
        frame = av.VideoFrame.from_ndarray(frame_data, format="gray")
        for packet in video_stream.encode(frame):
            container.mux(packet)

    for packet in video_stream.encode():
        container.mux(packet)
    container.close()

    frame_times_path = tmp_path / "nonexistent_frameTimes.mat"

    with pytest.raises(
        ValueError, match="frame_times_path argument must be a valid file path"
    ):
        load_camera_frame_times(frame_times_path, video_path, timeline_path)


def test_load_camera_frame_times_missing_video_file(tmp_path):
    """Missing video file raises ValueError."""
    from scipy.io import savemat

    # Create Timeline.
    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)
    timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.ones((10000, 1), dtype=np.float64),
            "hw": {"inputs": [{"name": "camSync", "arrayColumn": 1}]},
        }
    }
    timeline_path = tmp_path / "Timeline.mat"
    savemat(timeline_path, timeline_data)

    # Create frame_times file.
    frame_times_data = {
        "softData": {
            "frameTime": np.arange(30) / 30.0,
        }
    }
    frame_times_path = tmp_path / "frameTimes.mat"
    savemat(frame_times_path, frame_times_data)

    video_path = tmp_path / "nonexistent.mj2"

    with pytest.raises(
        ValueError, match="video_path argument must be a valid file path"
    ):
        load_camera_frame_times(frame_times_path, video_path, timeline_path)


def test_load_camera_frame_times_missing_cam_sync_channel(
    tmp_path, create_camera_test_files
):
    """Missing camSync channel raises ValueError."""
    from scipy.io import savemat

    frame_times_path, video_path, _ = create_camera_test_files

    # Create Timeline without camSync channel.
    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)
    timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.ones((10000, 1), dtype=np.float64),
            "hw": {"inputs": [{"name": "otherChannel", "arrayColumn": 1}]},
        }
    }
    timeline_path = tmp_path / "Timeline_bad.mat"
    savemat(timeline_path, timeline_data)

    with pytest.raises(ValueError, match="Could not find 'camSync' channel"):
        load_camera_frame_times(frame_times_path, video_path, timeline_path)
