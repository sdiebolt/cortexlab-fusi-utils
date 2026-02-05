"""Module for loading and processing behavioral data acquired on the fUSI rig."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import signal
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.stats import binned_statistic, zscore

from .timeline import load_camera_frame_times, load_timeline_data
from .utils import check_path


def load_wheel_velocity(
    rotary_encoder_path: str | Path,
    timeline_path: str | Path,
    target_times: NDArray[np.floating] | None = None,
    diameter_cm: float = 20.0,
    ticks_per_cycle: int = 4096,
    wheel_gain: float = 31.0,
    smooth_width_sec: float | None = 0.03,
) -> tuple[NDArray[np.floating], NDArray[np.float64]]:
    """Load wheel velocity data from rotary encoder.

    Parameters
    ----------
    rotary_encoder_path : str or pathlib.Path
        Path to the rotary encoder data file.
    timeline_path : str or pathlib.Path
        Path to the ``Timeline.mat`` file containing Timeline's data.
    target_times : numpy.ndarray, optional
        Target time points for binning (typically fUSI frame times). If None, returns
        raw unbinned data at Timeline timestamps.
    diameter_cm : float, default: 20.0
        Diameter of the wheel in centimeters.
    ticks_per_cycle : int, default: 4096
        Number of encoder ticks per full wheel rotation.
    wheel_gain : float, default: 31.0
        Wheel gain in cm per rotation (unused, kept for compatibility).
    smooth_width_sec : float, default: 0.03
        Width of the Gaussian smoothing kernel in seconds, or ``None`` for no smoothing.

    Returns
    -------
    times : (n_timepoints,) numpy.ndarray
        Time points corresponding to the wheel velocity values. If `target_times` is
        provided, this will be equal to `target_times`. Otherwise, it will be the
        Timeline timestamps.
    wheel_velocity : (n_timepoints,) numpy.ndarray
        Wheel velocity in cm/s. If `target_times` is provided, returns binned data at
        target times. Otherwise, returns raw data at Timeline timestamps.

    Raises
    ------
    FileNotFoundError
        If wheel position file or Timeline file is not found.

    Notes
    -----
    This function loads the rotary encoder data, removes artifacts,
    converts encoder ticks to position in cm, and computes smoothed velocity.
    The wheel parameters (diameter, ticks per cycle) are date and animal dependent.

    Examples
    --------
    Load and bin wheel velocity to fUSI frame times:

    >>> from cortexlab_fusi_utils.io import load_iq_block_times
    >>> block_times = load_iq_block_times("Timeline.mat")
    >>> times, wheel = load_wheel_velocity("rotaryEncoder.raw.npy", "Timeline.mat", block_times)

    Load raw unbinned wheel velocity at Timeline timestamps:

    >>> times, wheel_raw = load_wheel_velocity("rotaryEncoder.raw.npy", "Timeline.mat")
    """

    rotary_encoder_path = check_path(
        rotary_encoder_path, label="rotary_encoder_path", type="file"
    )

    rotary = np.load(rotary_encoder_path, allow_pickle=True)

    # We find and interpolate large jumps as they're likely artifacts.
    pos_tmp = rotary[:, 0].copy()
    pos_tmp[pos_tmp > 1e8] = 0

    diff_pos = np.insert(np.diff(pos_tmp), 0, 0)
    artefacts = np.where(np.abs(diff_pos) > 1000)[0]
    if len(artefacts) > 0:
        pos_tmp[artefacts] = pos_tmp[artefacts - 1]

    position_cm = np.pi * diameter_cm * pos_tmp / ticks_per_cycle

    # Rotary encoder timestamps are recorded by Timeline.
    wheel_times = load_timeline_data(timeline_path)["timestamps"]
    dt = float(np.median(np.diff(wheel_times)))

    wheel_velocity = np.gradient(position_cm, dt)

    # Gaussian smoothing should generally be applied to avoid sharp transitions, since
    # the wheel velocity signal comes from a rotary encoder with discrete steps.
    if smooth_width_sec is not None:
        wheel_velocity = gaussian_filter1d(wheel_velocity, smooth_width_sec / dt)

    if target_times is None:
        return wheel_times, wheel_velocity

    bin_edges = np.insert(
        target_times,
        len(target_times),
        target_times[-1] + np.median(np.diff(target_times)),
    )
    binned_velocity = binned_statistic(
        wheel_times, wheel_velocity, statistic="mean", bins=bin_edges
    ).statistic

    return target_times, binned_velocity


def _load_camera_data(
    camera_file_path: str | Path, timeline_path: str | Path, camera_key: str
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Load camera data and frame times from Facemap ``motSVD.npz`` file.

    Parameters
    ----------
    camera_file_path : str or pathlib.Path
        Path to the ``*_motSVD.npz`` file containing camera data.
    timeline_path : str or pathlib.Path
        Path to the ``Timeline.mat`` file containing Timeline's data.
    camera_key : str
        Key in the NPZ file to load (e.g., ``"pupil_size"`` or ``"pupil_pos"``).

    Returns
    -------
    camera_times : (n_timepoints,) numpy.ndarray
        Time points corresponding to the camera data.
    camera_data : (n_timepoints,) or (n_timepoints, n_dims) numpy
        Array of camera data loaded from the npz file.
    """
    camera_file_path = check_path(
        camera_file_path, label="camera_file_path", type="file"
    )

    session_path = camera_file_path.parent
    base_name = camera_file_path.stem.replace("_motSVD", "")
    frame_times_path = session_path / f"{base_name}_frameTimes.mat"
    video_path = session_path / f"{base_name}.mj2"

    camera_times = load_camera_frame_times(frame_times_path, video_path, timeline_path)

    npz_data = np.load(camera_file_path)
    if camera_key not in npz_data:
        available_keys = list(npz_data.keys())
        raise ValueError(
            f"NPZ file missing '{camera_key}' key. Available keys: {available_keys}"
        )

    camera_data = npz_data[camera_key]

    # Camera times and data may have different lengths due to inconsistencies in
    # Timeline?
    # TODO: Investigate if this can really happen.
    min_length = min(len(camera_times), len(camera_data))
    camera_times = camera_times[:min_length]
    camera_data = camera_data[:min_length]

    return camera_times, camera_data


def load_pupil_size(
    camera_file_path: str | Path,
    timeline_path: str | Path,
    target_times: NDArray[np.floating] | None = None,
    normalize_by_median: bool = True,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Load pupil size data from a Facemap ``motSVD.npz`` file.

    Parameters
    ----------
    camera_file_path : str or pathlib.Path
        Path to the ``*_motSVD.npz`` file containing pupil tracking data.
    timeline_path : str or pathlib.Path
        Path to the ``Timeline.mat`` file containing Timeline's data.
    target_times : numpy.ndarray, optional
        Target time points for binning (typically fUSI frame times). If not provided,
        returns raw unbinned data at camera frame times.
    normalize_by_median : bool, default: True
        Whether to normalize pupil size by dividing by the median value.

    Returns
    -------
    times : (n_timepoints,) numpy.ndarray
        Time points corresponding to the pupil size values. If `target_times` is
        provided, this will be equal to `target_times`. Otherwise, it will be the camera
        frame times.
    pupil_size : (n_timepoints,) numpy.ndarray
        Pupil size values, in pixels or normalized units if `normalize_by_median` is
        ``True``. If `target_times` is provided, returns binned data at target times.
        Otherwise, returns raw data at camera frame times.

    Notes
    -----
    This function loads pupil area from the `motSVD.npz` file, which is generated by
    Facemap (https://github.com/MouseLand/facemap), a framework for predicting neural
    activity from mouse orofacial movements. The `pupil_size` represents the area of the
    detected pupil in pixels. Normalization by median is recommended to make values
    comparable across sessions.

    Examples
    --------
    >>> from cortexlab_fusi_utils.io import load_iq_block_times
    >>> block_times = load_iq_block_times("Timeline.mat")
    >>> times, pupil = load_pupil_size(
    ...     "2024-01-15_001_ALD020_eyeCamRight_motSVD.npz",
    ...     "Timeline.mat",
    ...     block_times
    ... )
    """
    camera_times, pupil_size = _load_camera_data(
        camera_file_path, timeline_path, camera_key="pupil_size"
    )

    if normalize_by_median:
        median_size = np.nanmedian(pupil_size)
        if median_size > 0:
            pupil_size = pupil_size / median_size

    if target_times is None:
        return camera_times, pupil_size

    # Bin to target times.
    bin_edges = np.insert(
        target_times,
        len(target_times),
        target_times[-1] + np.median(np.diff(target_times)),
    )
    binned_pupil = binned_statistic(
        camera_times, pupil_size, statistic="mean", bins=bin_edges
    ).statistic

    return target_times, binned_pupil


def load_eye_position(
    camera_file_path: str | Path,
    timeline_path: str | Path,
    target_times: NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Load eye position data from a Facemap ``motSVD.npz`` file.

    Parameters
    ----------
    camera_file_path : str or pathlib.Path
        Path to the ``*_motSVD.npz`` file containing pupil tracking data.
    timeline_path : str or pathlib.Path
        Path to the ``Timeline.mat`` file containing Timeline's data.
    target_times : numpy.ndarray, optional
        Target time points for binning (typically fUSI frame times). If not provided,
        returns raw unbinned data at camera frame times.

    Returns
    -------
    times : (n_timepoints,) numpy.ndarray
        Time points corresponding to the eye position values. If `target_times` is
        provided, this will be equal to `target_times`. Otherwise, it will be the camera
        frame times.
    eye_position : (n_timepoints, 2) numpy.ndarray
        Eye position as ``(x, y)`` coordinates in pixels. If `target_times` is provided,
        returns binned data at target times. Otherwise, returns raw data at camera frame
        times.

    Raises
    ------
    FileNotFoundError
        If the camera file or Timeline file is not found.
    ValueError
        If the npz file does not contain the required 'pupil_pos' key.

    Notes
    -----
    This function loads pupil position from the motSVD.npz file, which is generated by
    Facemap (https://github.com/MouseLand/facemap), a framework for predicting neural
    activity from mouse orofacial movements. The pupil_pos represents the (x, y)
    coordinates of the pupil center in the camera frame.

    Examples
    --------
    Load and bin eye position to fUSI frame times:

    >>> from cortexlab_fusi_utils.io import load_iq_block_times
    >>> block_times = load_iq_block_times("Timeline.mat")
    >>> times, eye_pos = load_eye_position(
    ...     "2024-01-15_001_ALD020_eyeCamRight_motSVD.npz",
    ...     "Timeline.mat",
    ...     block_times
    ... )
    >>> # Access x and y coordinates.
    >>> x_pos = eye_pos[:, 0]
    >>> y_pos = eye_pos[:, 1]

    Load raw unbinned eye position at camera frame times:

    >>> times, eye_pos_raw = load_eye_position(
    ...     "2024-01-15_001_ALD020_eyeCamRight_motSVD.npz",
    ...     "Timeline.mat"
    ... )
    """
    camera_times, pupil_pos = _load_camera_data(
        camera_file_path, timeline_path, camera_key="pupil_pos"
    )

    if target_times is None:
        return camera_times, pupil_pos

    bin_edges = np.insert(
        target_times,
        len(target_times),
        target_times[-1] + np.median(np.diff(target_times)),
    )

    binned_x = binned_statistic(
        camera_times, pupil_pos[:, 0], statistic="mean", bins=bin_edges
    ).statistic

    binned_y = binned_statistic(
        camera_times, pupil_pos[:, 1], statistic="mean", bins=bin_edges
    ).statistic

    binned_position = np.column_stack([binned_x, binned_y])

    return target_times, binned_position


def load_motion_svd(
    camera_file_path: str | Path,
    timeline_path: str | Path,
    target_times: NDArray[np.floating] | None = None,
    svd_type: str = "motion_tc",
    apply_zscore: bool = True,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Load motion SVD coefficients from motSVD file.

    Parameters
    ----------
    camera_file_path : str or pathlib.Path
        Path to the ``*_motSVD.npz`` file containing motion SVD data.
    timeline_path : str or pathlib.Path
        Path to the ``Timeline.mat`` file containing Timeline's data.
    target_times : numpy.ndarray, optional
        Target time points for binning (typically fUSI frame times). If not provided,
        returns raw unbinned data at camera frame times.
    svd_type : str, default: "motion_tc"
        Type of SVD data to load. Options: "motion_tc" (motion energy) or "movie_tc"
        (raw video frames).
    apply_zscore : bool, default: True
        Whether to z-score each SVD component independently.

    Returns
    -------
    times : (n_timepoints,) numpy.ndarray
        Time points corresponding to the motion SVD coefficients. If `target_times` is
        provided, this will be equal to `target_times`. Otherwise, it will be the camera
        frame times.
    motion_svd : (n_timepoints, n_components) numpy.ndarray
        SVD coefficients. Each column is an SVD component. If `target_times` is
        provided, returns binned data at target times. Otherwise, returns raw data at
        camera frame times.

    Raises
    ------
    FileNotFoundError
        If the camera file or Timeline file is not found.
    ValueError
        If the npz file does not contain the required SVD key or invalid svd_type.

    Notes
    -----
    Motion SVD provides a low-dimensional representation of behavioral movements extracted
    from video data by Facemap (https://github.com/MouseLand/facemap), a framework for
    predicting neural activity from mouse orofacial movements. The "motion_tc" typically
    captures gross body movements, while "movie_tc" captures all visual variations in the
    video. Z-scoring is recommended to normalize component scales.

    Examples
    --------
    Load and bin motion SVD to fUSI frame times:

    >>> from cortexlab_fusi_utils.io import load_iq_block_times
    >>> block_times = load_iq_block_times("Timeline.mat")
    >>> times, motion_svd = load_motion_svd(
    ...     "2024-01-15_001_ALD020_frontCam_motSVD.npz",
    ...     "Timeline.mat",
    ...     block_times,
    ...     svd_type="motion_tc"
    ... )
    >>> # Access individual components.
    >>> first_component = motion_svd[:, 0]

    Load raw unbinned motion SVD at camera frame times:

    >>> times, motion_svd_raw = load_motion_svd(
    ...     "2024-01-15_001_ALD020_frontCam_motSVD.npz",
    ...     "Timeline.mat",
    ...     svd_type="motion_tc"
    ... )
    """
    if svd_type not in ["motion_tc", "movie_tc"]:
        raise ValueError(
            f"Invalid svd_type '{svd_type}'. Must be 'motion_tc' or 'movie_tc'."
        )

    camera_times, svd_data = _load_camera_data(
        camera_file_path, timeline_path, camera_key=svd_type
    )

    n_components = svd_data.shape[1] if svd_data.ndim > 1 else 1
    if svd_data.ndim == 1:
        svd_data = svd_data[:, np.newaxis]

    if target_times is None:
        if apply_zscore:
            svd_data = zscore(svd_data, axis=0, nan_policy="omit")
        return camera_times, svd_data

    bin_edges = np.insert(
        target_times,
        len(target_times),
        target_times[-1] + np.median(np.diff(target_times)),
    )

    binned_components = np.zeros((len(target_times), n_components))
    for i in range(n_components):
        binned_components[:, i] = binned_statistic(
            camera_times, svd_data[:, i], statistic="mean", bins=bin_edges
        ).statistic

    if apply_zscore:
        binned_components = zscore(binned_components, axis=0, nan_policy="omit")

    return target_times, binned_components


def compute_eye_movement(
    eye_position: NDArray[np.floating],
    dt: float,
) -> NDArray[np.float64]:
    """Compute eye movement speed from position data.

    Parameters
    ----------
    eye_position : (n_timepoints, 2) numpy.ndarray
        Eye position as (x, y) coordinates in pixels.
    dt : float
        Time step between samples in seconds.

    Returns
    -------
    (n_timepoints,) numpy.ndarray
        Eye movement speed in pixels per second.

    Notes
    -----
    Movement speed is computed as the Euclidean norm of position differences
    divided by the time step: ``speed[i] = ||pos[i] - pos[i-1]|| / dt``.
    The first value is set to 0.

    Examples
    --------
    >>> times, eye_pos = load_eye_position(...)
    >>> sampling_rate = 3.33  # Hz
    >>> dt = 1 / sampling_rate
    >>> eye_mvt = compute_eye_movement(eye_pos, dt)
    """
    if eye_position.ndim != 2 or eye_position.shape[1] != 2:
        raise ValueError(
            f"eye_position must be (n_timepoints, 2) array, got shape {eye_position.shape}"
        )

    dx = np.diff(eye_position[:, 0], prepend=eye_position[0, 0])
    dy = np.diff(eye_position[:, 1], prepend=eye_position[0, 1])

    # The movement speed is computed as the Euclidean distance over dt.
    movement_speed = np.sqrt(dx**2 + dy**2) / dt

    # We consider no movement before the first position.
    movement_speed[0] = 0

    return movement_speed


def _interpolate_nans(
    data: NDArray[np.floating],
    limit: int | None = None,
) -> NDArray[np.floating]:
    """Interpolate NaN values in a 1D array.

    Parameters
    ----------
    data : numpy.ndarray
        Input data with potential NaN values.
    limit : int, optional
        Maximum number of consecutive NaNs to interpolate. Longer gaps are left as NaN.

    Returns
    -------
    numpy.ndarray
        Data with NaNs interpolated.
    """
    data = data.copy()
    nans = np.isnan(data)

    if not np.any(nans):
        return data

    if limit is not None:
        nan_groups = np.split(
            np.where(nans)[0], np.where(np.diff(np.where(nans)[0]) != 1)[0] + 1
        )
        for group in nan_groups:
            if len(group) <= limit and len(group) > 0:
                valid = ~nans
                if np.any(valid):
                    interp_func = interp1d(
                        np.where(valid)[0],
                        data[valid],
                        kind="linear",
                        bounds_error=False,
                        fill_value="extrapolate",
                    )
                    data[group] = interp_func(group)
    else:
        valid = ~nans
        if np.any(valid):
            interp_func = interp1d(
                np.where(valid)[0],
                data[valid],
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate",
            )
            data[nans] = interp_func(np.where(nans)[0])

    return data


def _fill_nans(data: NDArray[np.floating]) -> NDArray[np.floating]:
    """Fill remaining NaN values using forward fill.

    Parameters
    ----------
    data : numpy.ndarray
        Input data with potential NaN values.

    Returns
    -------
    numpy.ndarray
        Data with NaNs filled.
    """
    data = data.copy()
    nans = np.isnan(data)

    if not np.any(nans):
        return data

    valid_indices = np.where(~nans)[0]
    if len(valid_indices) == 0:
        return data

    for i in range(len(data)):
        if nans[i]:
            # Find last valid value.
            prev_valid = valid_indices[valid_indices < i]
            if len(prev_valid) > 0:
                data[i] = data[prev_valid[-1]]

    return data


def _normalize_min_max(data: NDArray[np.floating]) -> NDArray[np.float64]:
    """Normalize data to ``[0, 1]`` range.

    Parameters
    ----------
    data : numpy.ndarray
        Input data.

    Returns
    -------
    numpy.ndarray
        Normalized data in ``[0, 1]`` range.
    """
    if np.all(np.isnan(data)):
        return data.astype(np.float64)

    data_min = np.nanmin(data)
    data_max = np.nanmax(data)

    if data_max - data_min == 0 or np.isnan(data_max) or np.isnan(data_min):
        return np.zeros_like(data, dtype=np.float64)

    return (data - data_min) / (data_max - data_min)


def compute_whisking(
    motion_svd: NDArray[np.floating],
    wheel_velocity: NDArray[np.floating] | None = None,
    sampling_rate: float | None = None,
    verify_sign: bool = True,
) -> NDArray[np.float64]:
    """Compute whisking intensity from motion SVD data.

    This function extracts whisking behavior from the first component of motion SVD
    by finding the rest point (mode of the distribution) and computing deviation from
    it.

    Parameters
    ----------
    motion_svd : (n_timepoints,) or (n_timepoints, n_components) numpy.ndarray
        Motion SVD coefficients. If 2D, only the first component is used.
    wheel_velocity : (n_timepoints,) numpy.ndarray, optional
        Wheel velocity data for sign verification. If provided and ``verify_sign=True``,
        the whisking sign is flipped if negatively correlated with wheel at slow
        timescales.
    sampling_rate : float, optional
        Sampling rate in Hertz. Used for filtering during sign verification. Required if
        ``wheel_velocity`` is provided.
    verify_sign : bool, default: True
        Whether to verify and correct whisking sign against wheel velocity.

    Returns
    -------
    (n_timepoints,) numpy.ndarray
        Whisking intensity normalized to ``[0, 1]`` range.

    Notes
    -----
    The whisking computation follows these steps:

    1. Extract first SVD component (if 2D input).
    2. Find rest point as the mode of the distribution using histogram.
    3. Compute absolute deviation from rest point.
    4. If wheel velocity provided and verify_sign=True: compute slow correlation
       and flip sign if negatively correlated.
    5. Normalize to ``[0, 1]`` range using percentiles (1st to 100th).

    Examples
    --------
    >>> times, motion_svd = load_motion_svd(..., svd_type="motion_tc", apply_zscore=False)
    >>> times, wheel = load_wheel_velocity(...)
    >>> whisking = compute_whisking(motion_svd, wheel_velocity=wheel)
    """
    if motion_svd.ndim == 2:
        motion_data = motion_svd[:, 0].copy()
    else:
        motion_data = motion_svd.copy()

    # The resting position is assumed to be the most frequent value. It is used to
    # compute absolute deviations representing whisking intensity.
    bins = np.arange(-1, 1, 0.02)
    hist, bin_edges = np.histogram(motion_data, bins=bins)
    rest_point = bins[np.argmax(hist)]

    whisking = np.abs(motion_data - rest_point)

    # If provided, we can verify that whisking and wheel are positively correlated
    # at slow timescales. If negatively correlated, we flip the sign of whisking.
    if verify_sign and wheel_velocity is not None:
        sos = signal.butter(3, 0.01, btype="lowpass", fs=sampling_rate, output="sos")

        valid_mask = ~(np.isnan(wheel_velocity) | np.isnan(whisking))
        if np.sum(valid_mask) > 0:
            slow_wheel = signal.sosfiltfilt(sos, wheel_velocity[valid_mask])
            slow_whisking = signal.sosfiltfilt(sos, whisking[valid_mask])

            correlation = np.corrcoef(slow_wheel, slow_whisking)[0, 1]

            # The threshold of -0.3 is arbitrary but indicates a moderate negative
            # correlation.
            if correlation < -0.3:
                whisking = -whisking

    whisking_normalized = (whisking - np.nanpercentile(whisking, 1)) / (
        np.nanpercentile(whisking, 100) - np.nanpercentile(whisking, 1)
    )

    whisking_normalized = np.clip(whisking_normalized, 0, 1)

    return whisking_normalized
