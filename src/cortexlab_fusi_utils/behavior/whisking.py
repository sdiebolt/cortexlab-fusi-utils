"""Computation functions for whisking behavioral data."""

import numpy as np
from numpy.typing import NDArray
from scipy import signal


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

    Notes
    -----
    If all values are NaN, the function returns the input cast to
    ``float64``. If the finite dynamic range is zero, it returns zeros.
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
        Sampling rate in Hertz. Used for filtering during sign verification. If
        not provided, sign verification is skipped even when ``wheel_velocity``
        is supplied.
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
    if verify_sign and wheel_velocity is not None and sampling_rate is not None:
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
