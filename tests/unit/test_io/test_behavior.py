"""Unit tests for cortexlab_fusi_utils.io.behavior module."""

import numpy as np
import pytest
from scipy.io import savemat

from cortexlab_fusi_utils.io.behavior import (
    compute_eye_movement,
    compute_whisking,
    load_eye_position,
    load_motion_svd,
    load_pupil_size,
    load_wheel_velocity,
)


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

    times, velocity = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=20.0,
        ticks_per_cycle=4096,
        smooth_width_sec=None,
    )

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert len(velocity) == len(target_times)
    assert velocity.dtype == np.float64
    # Velocity should be positive (since position increases).
    assert np.all(velocity >= 0)


def test_load_wheel_velocity_with_smoothing(create_test_files):
    """Test wheel velocity with Gaussian smoothing."""
    timeline_path, rotary_path = create_test_files

    target_times = np.arange(0.5, 10, 1.0)

    times, velocity = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=20.0,
        ticks_per_cycle=4096,
        smooth_width_sec=0.03,
    )

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert len(velocity) == len(target_times)
    assert velocity.dtype == np.float64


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

    times, velocity = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=target_times,
        diameter_cm=20.0,
        ticks_per_cycle=4096,
        smooth_width_sec=None,
    )

    # Function should run without errors and produce valid output.
    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert len(velocity) == len(target_times)
    assert not np.any(np.isnan(velocity))
    assert not np.any(np.isinf(velocity))


def test_load_wheel_velocity_raw_data(create_test_files):
    """Test loading raw unbinned wheel velocity."""
    timeline_path, rotary_path = create_test_files

    # Call without target_times to get raw data.
    times, velocity_raw = load_wheel_velocity(
        rotary_encoder_path=rotary_path,
        timeline_path=timeline_path,
        target_times=None,
        diameter_cm=20.0,
        ticks_per_cycle=4096,
        smooth_width_sec=None,
    )

    # Should return data at Timeline timestamps (10000 samples at 1kHz).
    assert len(times) == 10000
    assert len(velocity_raw) == 10000
    assert velocity_raw.dtype == np.float64
    assert np.all(velocity_raw >= 0)


# ============================================================================
# Helper fixtures for camera-based tests
# ============================================================================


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
    # Assume 10 fps, so 30 frames over 3 seconds at 0, 0.1, 0.2, ..., 2.9 seconds.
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

    # Use PyAV with mov container and jpeg2000 codec.
    # MOV with jpeg2000 creates MJ2-compatible files.
    container = av.open(str(video_path), mode="w", format="mov")
    video_stream: av.video.stream.VideoStream = container.add_stream(
        "jpeg2000", rate=10
    )  # type: ignore[assignment]
    video_stream.width = 100
    video_stream.height = 100
    video_stream.pix_fmt = "gray"  # Match production format (grayscale)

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

    # Flush stream.
    for packet in video_stream.encode():
        container.mux(packet)

    container.close()

    # Create motSVD.npz file with mock data.
    pupil_size = 100 + 10 * np.sin(np.arange(30) * 0.2)  # Oscillating pupil
    pupil_pos = np.column_stack(
        [50 + 5 * np.sin(np.arange(30) * 0.3), 50 + 5 * np.cos(np.arange(30) * 0.3)]
    )
    motion_tc = np.random.randn(30, 5)  # 5 SVD components

    npz_path = session_path / f"test_session_{camera_name}_motSVD.npz"
    np.savez(
        npz_path,
        pupil_size=pupil_size,
        pupil_pos=pupil_pos,
        motion_tc=motion_tc,
        movie_tc=motion_tc * 0.5,
    )

    return frame_times_path, timeline_path, session_path, npz_path, camera_name


# ============================================================================
# Tests for load_pupil_size
# ============================================================================


def test_load_pupil_size_basic(create_camera_files):
    """Basic test of pupil size loading."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    times, pupil = load_pupil_size(
        npz_path, timeline_path, target_times, normalize_by_median=False
    )

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert len(pupil) == len(target_times)
    assert pupil.dtype == np.float64
    assert np.all(pupil > 0)  # Pupil size should be positive


def test_load_pupil_size_with_normalization(create_camera_files):
    """Test pupil size with median normalization."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    times, pupil = load_pupil_size(
        npz_path, timeline_path, target_times, normalize_by_median=True
    )

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert len(pupil) == len(target_times)
    assert pupil.dtype == np.float64
    # With normalization, median should be around 1.0
    assert 0.5 < np.nanmedian(pupil) < 1.5


def test_load_pupil_size_missing_file(tmp_path):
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
        load_pupil_size("nonexistent.npz", timeline_path, np.array([1.0, 2.0]))


def test_load_pupil_size_missing_key(create_camera_files, tmp_path):
    """NPZ file missing pupil_size key raises ValueError."""
    import av
    from scipy.io import savemat

    frame_times_path, timeline_path, session_path, _, camera_name = create_camera_files

    # Create NPZ without pupil_size.
    bad_npz = session_path / f"bad_{camera_name}_motSVD.npz"
    np.savez(bad_npz, other_data=np.zeros(30))

    # Create corresponding frame_times file.
    bad_frame_times = session_path / f"bad_{camera_name}_frameTimes.mat"
    frame_times_data = {
        "softData": {
            "frameTime": np.arange(30) / 10.0,
        }
    }
    savemat(bad_frame_times, frame_times_data)

    # Create corresponding video file.
    bad_video = session_path / f"bad_{camera_name}.mj2"
    bad_container = av.open(str(bad_video), mode="w", format="mov")
    bad_stream: av.video.stream.VideoStream = bad_container.add_stream(
        "jpeg2000", rate=10
    )  # type: ignore[assignment]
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


def test_load_pupil_size_raw_data(create_camera_files):
    """Test loading raw unbinned pupil size."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    # Call without target_times to get raw data.
    times, pupil_raw = load_pupil_size(
        npz_path, timeline_path, target_times=None, normalize_by_median=False
    )

    # Should return data at camera frame times (30 frames).
    assert len(times) == 30
    assert len(pupil_raw) == 30
    assert pupil_raw.dtype == np.float64
    assert np.all(pupil_raw > 0)


# ============================================================================
# Tests for load_eye_position
# ============================================================================


def test_load_eye_position_basic(create_camera_files):
    """Basic test of eye position loading."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    times, eye_pos = load_eye_position(npz_path, timeline_path, target_times)

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert eye_pos.shape == (len(target_times), 2)
    assert eye_pos.dtype == np.float64


def test_load_eye_position_coordinates(create_camera_files):
    """Test that eye position has valid x, y coordinates."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    times, eye_pos = load_eye_position(npz_path, timeline_path, target_times)

    # Should have x and y coordinates.
    x_coords = eye_pos[:, 0]
    y_coords = eye_pos[:, 1]

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert len(x_coords) == len(target_times)
    assert len(y_coords) == len(target_times)
    assert np.all(np.isfinite(x_coords))
    assert np.all(np.isfinite(y_coords))


def test_load_eye_position_missing_key(create_camera_files, tmp_path):
    """NPZ file missing pupil_pos key raises ValueError."""
    import av
    from scipy.io import savemat

    frame_times_path, timeline_path, session_path, _, camera_name = create_camera_files

    # Create NPZ without pupil_pos.
    bad_npz = session_path / f"bad_{camera_name}_motSVD.npz"
    np.savez(bad_npz, pupil_size=np.zeros(30))

    # Create corresponding frame_times file.
    bad_frame_times = session_path / f"bad_{camera_name}_frameTimes.mat"
    frame_times_data = {
        "softData": {
            "frameTime": np.arange(30) / 10.0,
        }
    }
    savemat(bad_frame_times, frame_times_data)

    # Create corresponding video file.
    bad_video = session_path / f"bad_{camera_name}.mj2"
    bad_container = av.open(str(bad_video), mode="w", format="mov")
    bad_stream: av.video.stream.VideoStream = bad_container.add_stream(
        "jpeg2000", rate=10
    )  # type: ignore[assignment]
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


def test_load_eye_position_raw_data(create_camera_files):
    """Test loading raw unbinned eye position."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    # Call without target_times to get raw data.
    times, eye_pos_raw = load_eye_position(npz_path, timeline_path, target_times=None)

    # Should return data at camera frame times (30 frames) with x,y coordinates.
    assert len(times) == 30
    assert eye_pos_raw.shape == (30, 2)
    assert eye_pos_raw.dtype == np.float64
    assert np.all(np.isfinite(eye_pos_raw))


# ============================================================================
# Tests for load_motion_svd
# ============================================================================


def test_load_motion_svd_basic(create_camera_files):
    """Basic test of motion SVD loading."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    times, motion_svd = load_motion_svd(
        npz_path, timeline_path, target_times, svd_type="motion_tc", apply_zscore=False
    )

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert motion_svd.shape[0] == len(target_times)
    assert motion_svd.shape[1] > 0  # Should have components
    assert motion_svd.dtype == np.float64


def test_load_motion_svd_with_zscore(create_camera_files):
    """Test motion SVD with z-scoring."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    times, motion_svd = load_motion_svd(
        npz_path, timeline_path, target_times, svd_type="motion_tc", apply_zscore=True
    )

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert motion_svd.shape[0] == len(target_times)
    # After z-scoring, mean should be close to 0 and std close to 1.
    assert np.abs(np.nanmean(motion_svd[:, 0])) < 0.5


def test_load_motion_svd_movie_tc(create_camera_files):
    """Test loading movie_tc instead of motion_tc."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    target_times = np.array([1.5, 2.0, 2.5])

    times, motion_svd = load_motion_svd(
        npz_path, timeline_path, target_times, svd_type="movie_tc", apply_zscore=False
    )

    assert len(times) == len(target_times)
    assert np.array_equal(times, target_times)
    assert motion_svd.shape[0] == len(target_times)
    assert motion_svd.dtype == np.float64


def test_load_motion_svd_invalid_type(create_camera_files):
    """Invalid svd_type raises ValueError."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    with pytest.raises(ValueError, match="Invalid svd_type"):
        load_motion_svd(npz_path, timeline_path, np.array([1.5]), svd_type="invalid")


def test_load_motion_svd_raw_data(create_camera_files):
    """Test loading raw unbinned motion SVD."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    # Call without target_times to get raw data.
    times, motion_svd_raw = load_motion_svd(
        npz_path,
        timeline_path,
        target_times=None,
        svd_type="motion_tc",
        apply_zscore=False,
    )

    # Should return data at camera frame times (30 frames) with multiple components.
    assert len(times) == 30
    assert motion_svd_raw.shape[0] == 30
    assert motion_svd_raw.shape[1] > 0  # Should have components
    assert motion_svd_raw.dtype == np.float64


def test_load_motion_svd_raw_data_with_zscore(create_camera_files):
    """Test loading raw unbinned motion SVD with z-scoring."""
    frame_times_path, timeline_path, _, npz_path, _ = create_camera_files

    # Call without target_times but with z-scoring.
    times, motion_svd_raw = load_motion_svd(
        npz_path,
        timeline_path,
        target_times=None,
        svd_type="motion_tc",
        apply_zscore=True,
    )

    # Should return z-scored data at camera frame times.
    assert len(times) == 30
    assert motion_svd_raw.shape[0] == 30
    assert motion_svd_raw.dtype == np.float64
    # After z-scoring, mean should be close to 0.
    assert np.abs(np.nanmean(motion_svd_raw[:, 0])) < 0.5


# ============================================================================
# Tests for compute_eye_movement
# ============================================================================


def test_compute_eye_movement_basic():
    """Basic test of eye movement computation."""
    # Create simple position data: circle motion.
    t = np.linspace(0, 2 * np.pi, 100)
    eye_pos = np.column_stack([np.cos(t), np.sin(t)])
    dt = 0.1

    eye_mvt = compute_eye_movement(eye_pos, dt)

    assert len(eye_mvt) == len(eye_pos)
    assert eye_mvt.dtype == np.float64
    assert eye_mvt[0] == 0  # First value should be 0
    assert np.all(eye_mvt[1:] >= 0)  # Speed should be non-negative


def test_compute_eye_movement_stationary():
    """Eye movement for stationary eye should be zero."""
    eye_pos = np.column_stack([np.ones(100) * 50, np.ones(100) * 50])
    dt = 0.1

    eye_mvt = compute_eye_movement(eye_pos, dt)

    # All values should be close to 0 (stationary).
    assert np.allclose(eye_mvt, 0, atol=1e-10)


def test_compute_eye_movement_invalid_shape():
    """Invalid eye position shape raises ValueError."""
    eye_pos = np.ones(100)  # 1D instead of 2D

    with pytest.raises(ValueError, match="eye_position must be"):
        compute_eye_movement(eye_pos, 0.1)


def test_compute_eye_movement_with_nans():
    """Eye movement handles NaN values."""
    eye_pos = np.column_stack([np.ones(100), np.ones(100)])
    eye_pos[50, 0] = np.nan
    dt = 0.1

    eye_mvt = compute_eye_movement(eye_pos, dt)

    # Should handle NaN and produce output.
    assert len(eye_mvt) == len(eye_pos)
    # Movement around NaN position will be NaN.
    assert np.isnan(eye_mvt[50]) or np.isnan(eye_mvt[51])


# ============================================================================
# Tests for compute_whisking
# ============================================================================


def test_compute_whisking_basic():
    """Basic test of whisking computation."""
    motion_svd = np.random.randn(100)

    whisking = compute_whisking(motion_svd, wheel_velocity=None, verify_sign=False)

    assert len(whisking) == len(motion_svd)
    assert whisking.dtype == np.float64
    assert np.all(whisking >= 0)
    assert np.all(whisking <= 1)


def test_compute_whisking_2d_input():
    """Whisking handles 2D motion SVD input."""
    motion_svd = np.random.randn(100, 5)

    whisking = compute_whisking(motion_svd, wheel_velocity=None, verify_sign=False)

    # Should use first component.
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
    motion_svd = np.random.randn(100) * 10  # Large values

    whisking = compute_whisking(motion_svd, verify_sign=False)

    # Should be clipped to [0, 1].
    assert np.min(whisking) >= 0
    assert np.max(whisking) <= 1
