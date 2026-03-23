"""Computation functions for eye tracking behavioral data."""

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d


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
    """Interpolate NaN values in a one-dimensional array.

    Parameters
    ----------
    data : (n_samples,) numpy.ndarray
        Input data with potential NaN values.
    limit : int, optional
        Maximum number of consecutive NaNs to interpolate. Longer gaps are left as NaN.

    Returns
    -------
    (n_samples,) numpy.ndarray
        Copy of ``data`` with eligible NaN runs filled by linear interpolation.

    Notes
    -----
    When ``limit`` is ``None``, all NaN samples are interpolated provided at
    least one valid sample exists. When ``limit`` is specified, only NaN runs of
    length ``<= limit`` are filled.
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
                        fill_value=cast(Any, "extrapolate"),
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
                fill_value=cast(Any, "extrapolate"),
            )
            data[nans] = interp_func(np.where(nans)[0])

    return data


def _fill_nans(data: NDArray[np.floating]) -> NDArray[np.floating]:
    """Fill remaining NaN values using forward fill.

    Parameters
    ----------
    data : (n_samples,) numpy.ndarray
        Input data with potential NaN values.

    Returns
    -------
    (n_samples,) numpy.ndarray
        Copy of ``data`` with each NaN replaced by the most recent preceding
        valid sample when available.

    Notes
    -----
    Leading NaNs are preserved because no previous valid sample exists to carry
    forward.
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
