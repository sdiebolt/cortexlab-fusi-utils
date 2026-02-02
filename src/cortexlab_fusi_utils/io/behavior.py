"""Module for loading and processing behavioral data acquired on the fUSI rig."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.stats import binned_statistic

from .timeline import load_timeline_data


def load_wheel_velocity(
    rotary_encoder_path: str | Path,
    timeline_path: str | Path,
    target_times: NDArray[np.floating],
    diameter_cm: float = 20.0,
    ticks_per_cycle: int = 4096,
    wheel_gain: float = 31.0,
    gaussian_smooth: bool = True,
    smooth_width_sec: float = 0.03,
) -> NDArray[np.float64]:
    """Load and bin wheel velocity data from rotary encoder.

    Parameters
    ----------
    rotary_encoder_path : str or pathlib.Path
        Path to the rotary encoder data file.
    timeline_path : str or pathlib.Path
        Path to the ``Timeline.mat`` file containing Timeline's data.
    target_times : ndarray
        Target time points for binning (typically fUSI frame times).
    diameter_cm : float, default: 20.0
        Diameter of the wheel in centimeters.
    ticks_per_cycle : int, default: 4096
        Number of encoder ticks per full wheel rotation.
    wheel_gain : float, default: 31.0
        Wheel gain in cm per rotation (unused, kept for compatibility).
    gaussian_smooth : bool, default: True
        Whether to apply Gaussian smoothing to the velocity.
    smooth_width_sec : float, default: 0.03
        Width of the Gaussian smoothing kernel in seconds.

    Returns
    -------
    (n_timepoints,) numpy.ndarray
        Binned wheel velocity in cm/s.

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
    >>> from cortexlab_fusi_utils.io import load_iq_block_times
    >>> block_times = load_iq_block_times("Timeline.mat")
    >>> wheel = load_wheel_velocity("rotaryEncoder.raw.npy", "Timeline.mat", block_times)
    """

    rotary_encoder_path = Path(rotary_encoder_path).resolve()
    if not rotary_encoder_path.exists():
        raise FileNotFoundError(f"Wheel position file not found: {rotary_encoder_path}")

    rotary = np.load(rotary_encoder_path, allow_pickle=True)

    # We find and interpolate large jumps as they're likely artifacts.
    pos_tmp = rotary[:, 0].copy()
    pos_tmp[pos_tmp > 1e8] = 0

    diff_pos = np.insert(np.diff(pos_tmp), 0, 0)
    artefacts = np.where(np.abs(diff_pos) > 1000)[0]
    if len(artefacts) > 0:
        pos_tmp[artefacts] = pos_tmp[artefacts - 1]

    # Convert ticks to position in cm.
    position_cm = np.pi * diameter_cm * pos_tmp / ticks_per_cycle

    # Get wheel timestamps directly from Timeline.
    wheel_times = load_timeline_data(timeline_path)["timestamps"]
    dt = float(np.median(np.diff(wheel_times)))

    wheel_velocity = np.insert(np.diff(position_cm), 0, 0) / dt

    # Gaussian smoothing is applied to avoid sharp transitions.
    if gaussian_smooth:
        wheel_velocity = gaussian_filter1d(wheel_velocity, smooth_width_sec / dt)

    bin_edges = np.insert(
        target_times,
        len(target_times),
        target_times[-1] + np.median(np.diff(target_times)),
    )
    binned_wheel_velocity = binned_statistic(
        wheel_times, wheel_velocity, statistic="mean", bins=bin_edges
    ).statistic

    return binned_wheel_velocity
