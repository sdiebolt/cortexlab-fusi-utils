"""Module for loading behavioral data acquired on the fUSI rig."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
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
) -> pd.DataFrame:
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
    pandas.DataFrame
        DataFrame with a ``"time"``-named index and a single column:

        - ``wheel_velocity``: wheel velocity in cm/s.

        The index equals ``target_times`` when provided, otherwise the Timeline
        timestamps.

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
    >>> df = load_wheel_velocity("rotaryEncoder.raw.npy", "Timeline.mat", block_times)
    >>> df["wheel_velocity"]

    Load raw unbinned wheel velocity at Timeline timestamps:

    >>> df = load_wheel_velocity("rotaryEncoder.raw.npy", "Timeline.mat")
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
        return pd.DataFrame(
            {"wheel_velocity": wheel_velocity},
            index=pd.Index(wheel_times, name="time"),
        )

    bin_width = np.median(np.diff(target_times))
    bin_edges = np.append(
        target_times - bin_width / 2,
        target_times[-1] + bin_width / 2,
    )
    binned_velocity = binned_statistic(
        wheel_times, wheel_velocity, statistic="mean", bins=bin_edges
    ).statistic

    return pd.DataFrame(
        {"wheel_velocity": binned_velocity},
        index=pd.Index(target_times, name="time"),
    )


def _load_camera_data(
    camera_file_path: str | Path,
    timeline_path: str | Path,
    camera_key: str,
    cam_sync_channel_name: str = "camSync",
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
    cam_sync_channel_name : str, default: ``"camSync"``
        Name of the channel in Timeline's ``hw.inputs`` list that carries the
        camera sync signal.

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

    camera_times = load_camera_frame_times(
        frame_times_path,
        video_path,
        timeline_path,
        cam_sync_channel_name=cam_sync_channel_name,
    )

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
    cam_sync_channel_name: str = "camSync",
) -> pd.DataFrame:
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
    cam_sync_channel_name : str, default: ``"camSync"``
        Name of the channel in Timeline's ``hw.inputs`` list that carries the
        camera sync signal.

    Returns
    -------
    pandas.DataFrame
        DataFrame with a ``"time"``-named index and a single column:

        - ``pupil_size``: pupil size in pixels, or normalized units if
          `normalize_by_median` is ``True``.

        The index equals ``target_times`` when provided, otherwise the camera
        frame times.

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
    >>> df = load_pupil_size(
    ...     "2024-01-15_001_ALD020_eyeCamRight_motSVD.npz",
    ...     "Timeline.mat",
    ...     block_times
    ... )
    >>> df["pupil_size"]
    """
    camera_times, pupil_size = _load_camera_data(
        camera_file_path,
        timeline_path,
        camera_key="pupil_size",
        cam_sync_channel_name=cam_sync_channel_name,
    )

    if normalize_by_median:
        median_size = np.nanmedian(pupil_size)
        if median_size > 0:
            pupil_size = pupil_size / median_size

    if target_times is None:
        return pd.DataFrame(
            {"pupil_size": pupil_size},
            index=pd.Index(camera_times, name="time"),
        )

    bin_width = np.median(np.diff(target_times))
    bin_edges = np.append(
        target_times - bin_width / 2,
        target_times[-1] + bin_width / 2,
    )

    binned_pupil = binned_statistic(
        camera_times, pupil_size, statistic="mean", bins=bin_edges
    ).statistic

    return pd.DataFrame(
        {"pupil_size": binned_pupil},
        index=pd.Index(target_times, name="time"),
    )


def load_eye_position(
    camera_file_path: str | Path,
    timeline_path: str | Path,
    target_times: NDArray[np.floating] | None = None,
    cam_sync_channel_name: str = "camSync",
) -> pd.DataFrame:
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
    cam_sync_channel_name : str, default: ``"camSync"``
        Name of the channel in Timeline's ``hw.inputs`` list that carries the
        camera sync signal.

    Returns
    -------
    pandas.DataFrame
        DataFrame with a ``"time"``-named index and two columns:

        - ``x``: horizontal pupil position in pixels.
        - ``y``: vertical pupil position in pixels.

        The index equals ``target_times`` when provided, otherwise the camera
        frame times.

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
    >>> df = load_eye_position(
    ...     "2024-01-15_001_ALD020_eyeCamRight_motSVD.npz",
    ...     "Timeline.mat",
    ...     block_times
    ... )
    >>> df["x"]
    >>> df["y"]

    Load raw unbinned eye position at camera frame times:

    >>> df = load_eye_position(
    ...     "2024-01-15_001_ALD020_eyeCamRight_motSVD.npz",
    ...     "Timeline.mat"
    ... )
    """
    camera_times, pupil_pos = _load_camera_data(
        camera_file_path,
        timeline_path,
        camera_key="pupil_pos",
        cam_sync_channel_name=cam_sync_channel_name,
    )

    if target_times is None:
        return pd.DataFrame(
            {"x": pupil_pos[:, 0], "y": pupil_pos[:, 1]},
            index=pd.Index(camera_times, name="time"),
        )

    bin_width = np.median(np.diff(target_times))
    bin_edges = np.append(
        target_times - bin_width / 2,
        target_times[-1] + bin_width / 2,
    )

    binned_position = binned_statistic(
        camera_times, pupil_pos.T, statistic="mean", bins=bin_edges
    ).statistic.T

    return pd.DataFrame(
        {"x": binned_position[:, 0], "y": binned_position[:, 1]},
        index=pd.Index(target_times, name="time"),
    )


def load_motion_svd(
    camera_file_path: str | Path,
    timeline_path: str | Path,
    target_times: NDArray[np.floating] | None = None,
    svd_type: str = "motion_tc",
    apply_zscore: bool = True,
    cam_sync_channel_name: str = "camSync",
) -> pd.DataFrame:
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
    cam_sync_channel_name : str, default: ``"camSync"``
        Name of the channel in Timeline's ``hw.inputs`` list that carries the
        camera sync signal.

    Returns
    -------
    pandas.DataFrame
        DataFrame with a ``"time"``-named index and one column per SVD component,
        named ``component_00``, ``component_01``, etc. (zero-padded to the width
        needed for the total number of components).

        The index equals ``target_times`` when provided, otherwise the camera
        frame times.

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
    >>> df = load_motion_svd(
    ...     "2024-01-15_001_ALD020_frontCam_motSVD.npz",
    ...     "Timeline.mat",
    ...     block_times,
    ...     svd_type="motion_tc"
    ... )
    >>> df["component_00"]

    Load raw unbinned motion SVD at camera frame times:

    >>> df = load_motion_svd(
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
        camera_file_path,
        timeline_path,
        camera_key=svd_type,
        cam_sync_channel_name=cam_sync_channel_name,
    )

    if svd_data.ndim == 1:
        svd_data = svd_data[:, np.newaxis]

    n_components = svd_data.shape[1]
    width = len(str(n_components - 1))
    columns = [f"component_{i:0{width}d}" for i in range(n_components)]

    if target_times is None:
        if apply_zscore:
            svd_data = zscore(svd_data, axis=0, nan_policy="omit")
        return pd.DataFrame(
            svd_data,
            columns=columns,
            index=pd.Index(camera_times, name="time"),
        )

    bin_width = np.median(np.diff(target_times))
    bin_edges = np.append(
        target_times - bin_width / 2,
        target_times[-1] + bin_width / 2,
    )

    binned_components = binned_statistic(
        camera_times, svd_data.T, statistic="mean", bins=bin_edges
    ).statistic.T

    if apply_zscore:
        binned_components = zscore(binned_components, axis=0, nan_policy="omit")

    return pd.DataFrame(
        binned_components,
        columns=columns,
        index=pd.Index(target_times, name="time"),
    )
