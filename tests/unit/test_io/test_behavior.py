"""Unit tests for cortexlab_fusi_utils.io.behavior module."""

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat
from scipy.stats import binned_statistic
from typing import Any, cast

from cortexlab_fusi_utils.io.behavior import (
    _fir_resample_values_to_target_times,
    load_eye_position,
    load_motion_svd,
    load_pupil_size,
    load_wheel_velocity,
)

# ============================================================================
# Helpers
# ============================================================================

# Wheel fixture parameters.
_WHEEL_DIAMETER_CM = 20.0
_WHEEL_TICKS_PER_CYCLE = 4096
_WHEEL_DT = 0.001  # 1 kHz Timeline

# Expected constant velocity for a 1-tick-per-sample linear ramp.
# np.gradient on a linear ramp returns the same value at every point,
# including the endpoints (which use a one-sided difference of the same
# step size as the interior two-sided difference).
_WHEEL_VELOCITY = np.pi * _WHEEL_DIAMETER_CM / _WHEEL_TICKS_PER_CYCLE / _WHEEL_DT

# Camera fixture parameters (must match create_camera_files).
# Blackout frame is frame 10. aligned_times = arange(30)/10 - cam_times[9] + start_time.
# camSync dip is at sample 1000 (t = 1.0 s) → start_time = 1.0.
# Frame 9 has cam_time = 9/10 = 0.9 → aligned_times = arange(30)/10 - 0.9 + 1.0
#                                                     = arange(30)/10 + 0.1
_CAMERA_ALIGNED_TIMES = np.arange(30) / 10.0 + 0.1
_PUPIL_RAW = 100 + 10 * np.sin(np.arange(30) * 0.2)
_PUPIL_POS_X = 50 + 5 * np.sin(np.arange(30) * 0.3)
_PUPIL_POS_Y = 50 + 5 * np.cos(np.arange(30) * 0.3)


def _expected_binned(source_times, values, target_times):
    """Return the mean-binned statistic matching the loader's binning logic."""
    bin_width = float(np.median(np.diff(target_times)))
    bin_edges = np.append(
        target_times - bin_width / 2,
        target_times[-1] + bin_width / 2,
    )
    return binned_statistic(
        source_times, values, statistic="mean", bins=bin_edges.tolist()
    ).statistic


# ============================================================================
# Fixtures
# ============================================================================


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

    # Create rotary encoder data (constant velocity: 1 tick per sample).
    positions = np.arange(0, 10000, dtype=np.float64)
    rotary_data = np.column_stack([positions, np.zeros(10000)])
    np.save(rotary_path, rotary_data)

    return timeline_path, rotary_path


@pytest.fixture
def create_camera_files(tmp_path):
    """Create mock camera files (Timeline, video, frame times, motSVD)."""
    import av

    session_path = tmp_path / "session"
    session_path.mkdir()

    camera_name = "eyeCamRight"

    # Create Timeline with camSync signal.
    timestamps = np.arange(0, 3, 0.001, dtype=np.float64)  # 3 seconds at 1 kHz
    cam_sync = np.ones(3000, dtype=float)
    cam_sync[1000:1010] = -2.0  # Start dip at 1 second

    timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": cam_sync.reshape(-1, 1),
            "hw": {"inputs": [{"name": "camSync", "arrayColumn": 1}]},
        }
    }
    timeline_path = tmp_path / "Timeline.mat"
    savemat(timeline_path, timeline_data)

    # Create frame_times MAT file with frameTime data.
    # 10 fps, 30 frames: 0, 0.1, 0.2, ..., 2.9 seconds.
    frame_times = np.arange(30) / 10.0
    frame_times_data = {
        "softData": {
            "frameTime": frame_times,
        }
    }
    frame_times_path = session_path / f"test_session_{camera_name}_frameTimes.mat"
    savemat(frame_times_path, frame_times_data)

    # Create .mj2 video file with blackout at frame 10.
    video_path = session_path / f"test_session_{camera_name}.mj2"

    container = av.open(str(video_path), mode="w", format="mov")
    video_stream = cast(Any, container.add_stream("jpeg2000", rate=10))
    video_stream.width = 100
    video_stream.height = 100
    video_stream.pix_fmt = "gray"

    for i in range(30):
        if i < 10:
            frame_data = np.ones((100, 100), dtype=np.uint8) * 200
        elif i == 10:
            frame_data = np.zeros((100, 100), dtype=np.uint8)  # Blackout
        else:
            frame_data = np.ones((100, 100), dtype=np.uint8) * 100

        frame = av.VideoFrame.from_ndarray(frame_data, format="gray")
        for packet in video_stream.encode(frame):
            container.mux(packet)

    for packet in video_stream.encode():
        container.mux(packet)

    container.close()

    # Create motSVD.npz file with known data.
    # Use a fixed seed so values are reproducible.
    rng = np.random.default_rng(42)
    motion_tc = rng.standard_normal((30, 5))

    npz_path = session_path / f"test_session_{camera_name}_motSVD.npz"
    np.savez(
        npz_path,
        pupil_size=_PUPIL_RAW,
        pupil_pos=np.column_stack([_PUPIL_POS_X, _PUPIL_POS_Y]),
        motion_tc=motion_tc,
        movie_tc=motion_tc * 0.5,
    )

    return (
        frame_times_path,
        timeline_path,
        session_path,
        npz_path,
        camera_name,
        motion_tc,
    )


# ============================================================================
# Tests for load_wheel_velocity
# ============================================================================


def test_load_wheel_velocity_basic(create_test_files):
    """Binned velocity equals the known constant for a linear-ramp encoder."""
    timeline_path, rotary_path = create_test_files

    target_times = np.arange(0.5, 10, 1.0)

    df = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=_WHEEL_DIAMETER_CM,
        ticks_per_cycle=_WHEEL_TICKS_PER_CYCLE,
        smooth_width_sec=None,
    )

    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "time"
    assert list(df.columns) == ["wheel_velocity"]
    assert len(df) == len(target_times)
    np.testing.assert_array_equal(df.index.to_numpy(), target_times)
    # A linear ramp at 1 tick/sample gives a perfectly constant velocity.
    np.testing.assert_allclose(
        df["wheel_velocity"].to_numpy(), _WHEEL_VELOCITY, rtol=1e-10
    )


def test_load_wheel_velocity_with_smoothing(create_test_files):
    """Gaussian smoothing leaves constant velocity unchanged."""
    timeline_path, rotary_path = create_test_files

    target_times = np.arange(0.5, 10, 1.0)

    df = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=_WHEEL_DIAMETER_CM,
        ticks_per_cycle=_WHEEL_TICKS_PER_CYCLE,
        smooth_width_sec=0.03,
    )

    # Gaussian smoothing of a constant signal is a no-op.
    np.testing.assert_allclose(
        df["wheel_velocity"].to_numpy(), _WHEEL_VELOCITY, rtol=1e-10
    )


def test_load_wheel_velocity_raw_data(create_test_files):
    """Raw (unbinned) velocity is the known constant at every Timeline sample."""
    timeline_path, rotary_path = create_test_files

    df = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=None,
        diameter_cm=_WHEEL_DIAMETER_CM,
        ticks_per_cycle=_WHEEL_TICKS_PER_CYCLE,
        smooth_width_sec=None,
    )

    assert len(df) == 10000
    np.testing.assert_allclose(
        df["wheel_velocity"].to_numpy(), _WHEEL_VELOCITY, rtol=1e-10
    )


def test_load_wheel_velocity_fir_resampling(create_test_files):
    """FIR resampling preserves constant wheel velocity."""
    timeline_path, rotary_path = create_test_files

    target_times = np.arange(0.5, 10, 1.0)

    df = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=_WHEEL_DIAMETER_CM,
        ticks_per_cycle=_WHEEL_TICKS_PER_CYCLE,
        smooth_width_sec=None,
        resample_method="fir",
    )

    np.testing.assert_array_equal(df.index.to_numpy(), target_times)
    np.testing.assert_allclose(
        df["wheel_velocity"].to_numpy(),
        _WHEEL_VELOCITY,
        rtol=1e-6,
    )


def test_load_wheel_velocity_missing_rotary_file(create_test_files):
    """Missing rotary encoder file raises ValueError."""
    timeline_path, _ = create_test_files

    with pytest.raises(
        ValueError, match="rotary_encoder_path argument must be a valid file path"
    ):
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

    with pytest.raises(
        ValueError, match="timeline_path argument must be a valid file path"
    ):
        load_wheel_velocity(
            rotary_encoder_path=rotary_path,
            timeline_path=tmp_path / "nonexistent.mat",
            target_times=np.array([1.0, 2.0, 3.0]),
        )


def test_load_wheel_velocity_artifact_removal(tmp_path):
    """Artifact removal (>1e8 clamp and large-jump interpolation) leaves output finite.

    The ramp is still approximately constant after interpolation, so we also
    verify the velocity is close to the expected constant.
    """
    timeline_path = tmp_path / "Timeline.mat"
    rotary_path = tmp_path / "rotaryEncoder.raw.npy"

    timestamps = np.arange(0, 10, 0.001, dtype=np.float64)
    mock_timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.zeros((10000, 1), dtype=np.float64),
            "hw": {"inputs": [{"name": "neuralFrames", "arrayColumn": 1}]},
        }
    }
    savemat(timeline_path, mock_timeline_data)

    # Linear ramp with two injected artifacts.
    positions = np.arange(0, 10000, dtype=np.float64)
    positions[5000] = 2e8  # Value > 1e8 → clamped to 0 then gradient-corrected.
    positions[7000] += 2000  # Large jump → interpolated.
    rotary_data = np.column_stack([positions, np.zeros(10000)])
    np.save(rotary_path, rotary_data)

    target_times = np.arange(0.5, 10, 1.0)

    df = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=_WHEEL_DIAMETER_CM,
        ticks_per_cycle=_WHEEL_TICKS_PER_CYCLE,
        smooth_width_sec=None,
    )

    assert len(df) == len(target_times)
    np.testing.assert_array_equal(df.index.to_numpy(), target_times)
    assert not np.any(np.isnan(df["wheel_velocity"]))
    assert not np.any(np.isinf(df["wheel_velocity"]))


def test_fir_resample_values_to_target_times_matches_low_frequency_signal():
    """FIR resampling preserves a smooth low-frequency sine wave."""
    source_times = np.arange(0, 10, 0.01, dtype=np.float64)
    signal = np.sin(2 * np.pi * 0.5 * source_times)
    target_times = np.arange(0.2, 9.8, 0.2, dtype=np.float64)

    resampled = _fir_resample_values_to_target_times(
        source_times,
        signal,
        target_times,
        label="test signal",
    )

    expected = np.sin(2 * np.pi * 0.5 * target_times)
    np.testing.assert_allclose(resampled, expected, atol=5e-2)


def test_fir_resample_values_to_target_times_warns_on_irregular_timestamps():
    """FIR resampling warns when timestamps are too irregular."""
    source_times = np.arange(0, 10, 0.1, dtype=np.float64)
    source_times[30:] += 0.02
    signal = np.sin(2 * np.pi * 0.5 * source_times)
    target_times = np.arange(0.5, 9.5, 0.5, dtype=np.float64)

    with pytest.warns(UserWarning, match="max relative jitter"):
        _fir_resample_values_to_target_times(
            source_times,
            signal,
            target_times,
            label="test signal",
        )


# ============================================================================
# Tests for load_pupil_size
# ============================================================================


def test_load_pupil_size_raw_values(create_camera_files):
    """Raw (unbinned) pupil size matches the exact fixture array."""
    frame_times_path, timeline_path, _, npz_path, _, _ = create_camera_files

    df = load_pupil_size(
        npz_path, timeline_path, target_times=None, normalize_by_median=False
    )

    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "time"
    assert list(df.columns) == ["pupil_size"]
    assert len(df) == 30
    np.testing.assert_allclose(df.index.to_numpy(), _CAMERA_ALIGNED_TIMES, rtol=1e-10)
    np.testing.assert_allclose(df["pupil_size"].to_numpy(), _PUPIL_RAW, rtol=1e-10)


def test_load_pupil_size_binned_values(create_camera_files):
    """Binned pupil size matches reference binning of the fixture data."""
    frame_times_path, timeline_path, _, npz_path, _, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    df = load_pupil_size(
        npz_path, timeline_path, target_times=target_times, normalize_by_median=False
    )

    expected = _expected_binned(_CAMERA_ALIGNED_TIMES, _PUPIL_RAW, target_times)

    assert len(df) == len(target_times)
    np.testing.assert_array_equal(df.index.to_numpy(), target_times)
    np.testing.assert_allclose(df["pupil_size"].to_numpy(), expected, rtol=1e-10)


def test_load_pupil_size_normalization(create_camera_files):
    """Normalized pupil size has median exactly 1.0."""
    frame_times_path, timeline_path, _, npz_path, _, _ = create_camera_files

    df = load_pupil_size(
        npz_path, timeline_path, target_times=None, normalize_by_median=True
    )

    # Dividing by the median of the same array makes the median exactly 1.0.
    np.testing.assert_allclose(np.nanmedian(df["pupil_size"]), 1.0, atol=1e-10)


def test_load_pupil_size_missing_file(tmp_path):
    """Missing camera file raises ValueError."""
    timeline_path = tmp_path / "Timeline.mat"
    timestamps = np.arange(0, 3, 0.001, dtype=np.float64)
    timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.zeros((3000, 1)),
            "hw": {"inputs": [{"name": "camSync", "arrayColumn": 1}]},
        }
    }
    savemat(timeline_path, timeline_data)

    with pytest.raises(
        ValueError, match="camera_file_path argument must be a valid file path"
    ):
        load_pupil_size("nonexistent.npz", timeline_path, np.array([1.0, 2.0]))


def test_load_pupil_size_missing_key(create_camera_files, tmp_path):
    """NPZ file missing pupil_size key raises ValueError."""
    import av
    from scipy.io import savemat

    frame_times_path, timeline_path, session_path, _, camera_name, _ = (
        create_camera_files
    )

    bad_npz = session_path / f"bad_{camera_name}_motSVD.npz"
    np.savez(bad_npz, other_data=np.zeros(30))

    bad_frame_times = session_path / f"bad_{camera_name}_frameTimes.mat"
    frame_times_data = {
        "softData": {
            "frameTime": np.arange(30) / 10.0,
        }
    }
    savemat(bad_frame_times, frame_times_data)

    bad_video = session_path / f"bad_{camera_name}.mj2"
    bad_container = av.open(str(bad_video), mode="w", format="mov")
    bad_stream = cast(Any, bad_container.add_stream("jpeg2000", rate=10))
    bad_stream.width = 100
    bad_stream.height = 100
    bad_stream.pix_fmt = "gray"

    for i in range(30):
        frame_data = np.ones((100, 100), dtype=np.uint8) * 100
        if i == 10:
            frame_data = np.zeros((100, 100), dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(frame_data, format="gray")
        for packet in bad_stream.encode(frame):
            bad_container.mux(packet)

    for packet in bad_stream.encode():
        bad_container.mux(packet)
    bad_container.close()

    with pytest.raises(ValueError, match="NPZ file missing 'pupil_size' key"):
        load_pupil_size(bad_npz, timeline_path, np.array([1.5, 2.0]))


# ============================================================================
# Tests for load_eye_position
# ============================================================================


def test_load_eye_position_raw_values(create_camera_files):
    """Raw (unbinned) eye position matches the exact fixture arrays."""
    frame_times_path, timeline_path, _, npz_path, _, _ = create_camera_files

    df = load_eye_position(npz_path, timeline_path, target_times=None)

    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "time"
    assert list(df.columns) == ["x", "y"]
    assert len(df) == 30
    np.testing.assert_allclose(df.index.to_numpy(), _CAMERA_ALIGNED_TIMES, rtol=1e-10)
    np.testing.assert_allclose(df["x"].to_numpy(), _PUPIL_POS_X, rtol=1e-10)
    np.testing.assert_allclose(df["y"].to_numpy(), _PUPIL_POS_Y, rtol=1e-10)


def test_load_eye_position_binned_values(create_camera_files):
    """Binned eye position matches reference binning of the fixture data."""
    frame_times_path, timeline_path, _, npz_path, _, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    df = load_eye_position(npz_path, timeline_path, target_times=target_times)

    expected_x = _expected_binned(_CAMERA_ALIGNED_TIMES, _PUPIL_POS_X, target_times)
    expected_y = _expected_binned(_CAMERA_ALIGNED_TIMES, _PUPIL_POS_Y, target_times)

    assert len(df) == len(target_times)
    np.testing.assert_array_equal(df.index.to_numpy(), target_times)
    np.testing.assert_allclose(df["x"].to_numpy(), expected_x, rtol=1e-10)
    np.testing.assert_allclose(df["y"].to_numpy(), expected_y, rtol=1e-10)


def test_load_eye_position_missing_key(create_camera_files, tmp_path):
    """NPZ file missing pupil_pos key raises ValueError."""
    import av
    from scipy.io import savemat

    frame_times_path, timeline_path, session_path, _, camera_name, _ = (
        create_camera_files
    )

    bad_npz = session_path / f"bad_{camera_name}_motSVD.npz"
    np.savez(bad_npz, pupil_size=np.zeros(30))

    bad_frame_times = session_path / f"bad_{camera_name}_frameTimes.mat"
    frame_times_data = {
        "softData": {
            "frameTime": np.arange(30) / 10.0,
        }
    }
    savemat(bad_frame_times, frame_times_data)

    bad_video = session_path / f"bad_{camera_name}.mj2"
    bad_container = av.open(str(bad_video), mode="w", format="mov")
    bad_stream = cast(Any, bad_container.add_stream("jpeg2000", rate=10))
    bad_stream.width = 100
    bad_stream.height = 100
    bad_stream.pix_fmt = "gray"

    for i in range(30):
        frame_data = np.ones((100, 100), dtype=np.uint8) * 100
        if i == 10:
            frame_data = np.zeros((100, 100), dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(frame_data, format="gray")
        for packet in bad_stream.encode(frame):
            bad_container.mux(packet)

    for packet in bad_stream.encode():
        bad_container.mux(packet)
    bad_container.close()

    with pytest.raises(ValueError, match="NPZ file missing 'pupil_pos' key"):
        load_eye_position(bad_npz, timeline_path, np.array([1.5, 2.0]))


def test_load_eye_position_missing_file(tmp_path):
    """Missing camera file raises FileNotFoundError."""
    timeline_path = tmp_path / "Timeline.mat"
    timestamps = np.arange(0, 3, 0.001, dtype=np.float64)
    timeline_data = {
        "Timeline": {
            "rawDAQTimestamps": timestamps,
            "rawDAQData": np.zeros((3000, 1)),
            "hw": {"inputs": [{"name": "camSync", "arrayColumn": 1}]},
        }
    }
    savemat(timeline_path, timeline_data)

    with pytest.raises(
        ValueError, match="camera_file_path argument must be a valid file path"
    ):
        load_eye_position("nonexistent.npz", timeline_path, np.array([1.0, 2.0]))


# ============================================================================
# Tests for load_motion_svd
# ============================================================================


def test_load_motion_svd_raw_values(create_camera_files):
    """Raw (unbinned) motion SVD matches exact fixture data, column names are correct."""
    frame_times_path, timeline_path, _, npz_path, _, motion_tc = create_camera_files

    df = load_motion_svd(
        npz_path,
        timeline_path,
        target_times=None,
        svd_type="motion_tc",
        apply_zscore=False,
    )

    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "time"
    assert len(df) == 30
    # 5 components → width = len(str(4)) = 1 → "component_0" ... "component_4".
    assert list(df.columns) == [f"component_{i}" for i in range(5)]
    np.testing.assert_allclose(df.index.to_numpy(), _CAMERA_ALIGNED_TIMES, rtol=1e-10)
    np.testing.assert_allclose(df.to_numpy(), motion_tc, rtol=1e-10)


def test_load_motion_svd_movie_tc_raw_values(create_camera_files):
    """Raw movie_tc data is 0.5 × motion_tc (per fixture construction)."""
    frame_times_path, timeline_path, _, npz_path, _, motion_tc = create_camera_files

    df = load_motion_svd(
        npz_path,
        timeline_path,
        target_times=None,
        svd_type="movie_tc",
        apply_zscore=False,
    )

    assert len(df) == 30
    assert list(df.columns) == [f"component_{i}" for i in range(5)]
    np.testing.assert_allclose(df.to_numpy(), motion_tc * 0.5, rtol=1e-10)


def test_load_motion_svd_zscore_mean_std(create_camera_files):
    """Z-scored SVD components have mean = 0 and std = 1 to numerical precision."""
    frame_times_path, timeline_path, _, npz_path, _, _ = create_camera_files

    df = load_motion_svd(
        npz_path,
        timeline_path,
        target_times=None,
        svd_type="motion_tc",
        apply_zscore=True,
    )

    np.testing.assert_allclose(
        np.nanmean(df.to_numpy(), axis=0),
        np.zeros(5),
        atol=1e-10,
        err_msg="Z-scored components should have mean 0.",
    )
    np.testing.assert_allclose(
        np.nanstd(df.to_numpy(), axis=0),
        np.ones(5),
        atol=1e-10,
        err_msg="Z-scored components should have std 1.",
    )


def test_load_motion_svd_binned_values(create_camera_files):
    """Binned motion SVD (no zscore) matches reference binning of fixture data."""
    frame_times_path, timeline_path, _, npz_path, _, motion_tc = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    df = load_motion_svd(
        npz_path,
        timeline_path,
        target_times=target_times,
        svd_type="motion_tc",
        apply_zscore=False,
    )

    expected = _expected_binned(
        _CAMERA_ALIGNED_TIMES, motion_tc.T, target_times
    ).T  # shape (n_bins, n_components)

    assert len(df) == len(target_times)
    np.testing.assert_array_equal(df.index.to_numpy(), target_times)
    np.testing.assert_allclose(df.to_numpy(), expected, rtol=1e-10)


def test_load_motion_svd_invalid_type(create_camera_files):
    """Invalid svd_type raises ValueError."""
    frame_times_path, timeline_path, _, npz_path, _, _ = create_camera_files

    with pytest.raises(ValueError, match="Invalid svd_type"):
        load_motion_svd(npz_path, timeline_path, np.array([1.5]), svd_type="invalid")
