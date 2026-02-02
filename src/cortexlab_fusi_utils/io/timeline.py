"""Utilities for loading fUSI timing information from Timeline files.

This module provides functions to extract block timing information from fUSI recordings
synchronized using Timeline (part of Rigbox, see
https://cortex-lab.github.io/Rigbox/Timeline.html), which are specific to the Cortexlab
acquisition setup.
"""

from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from confusius.io.utils import check_path
from scipy.io import loadmat


def _remove_single_datapoint_onsets(
    ttl_signal: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Remove spurious single-sample TTL pulses from a signal.

    Single-sample pulses are typically noise or artifacts and should be removed
    before extracting onset times.

    Parameters
    ----------
    ttl_signal : numpy.ndarray
        TTL signal array.

    Returns
    -------
    numpy.ndarray
        TTL signal with single-sample pulses removed.
    """
    ttl_signal = ttl_signal.copy()
    diff_signal = np.diff(ttl_signal)

    onsets = np.where(diff_signal > 0)[0]
    offsets = np.where(diff_signal < 0)[0]

    if len(onsets) == 0 or len(offsets) == 0:
        return ttl_signal

    # If first offset is before first onset, signal starts high.
    if offsets[0] < onsets[0]:
        offsets = offsets[1:]

    n_pulses = min(len(onsets), len(offsets))
    onsets = onsets[:n_pulses]
    offsets = offsets[:n_pulses]

    # Pulses that are only 1 sample long are spurious.
    single_sample_mask = (offsets - onsets) == 1
    for onset_idx in onsets[single_sample_mask]:
        ttl_signal[onset_idx + 1] = 0

    return ttl_signal


def _ttl_to_times(
    timestamps: npt.NDArray[np.floating],
    ttl_signal: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Convert TTL signal to onset times.

    Parameters
    ----------
    timestamps : numpy.ndarray
        Timestamp array corresponding to each sample in the TTL signal.
    ttl_signal : numpy.ndarray
        TTL signal array.

    Returns
    -------
    numpy.ndarray
        Array of TTL onset times in the same units as timestamps.
    """
    diff_signal = np.diff(ttl_signal)
    onset_indices = np.where(diff_signal > 0)[0] + 1
    return timestamps[onset_indices]


class TimelineDataDict(TypedDict):
    """Dictionary type for Timeline data."""

    timestamps: npt.NDArray[np.floating]
    input_channels: list[dict] | dict
    daq_data: npt.NDArray[np.floating]


def load_timeline_data(timeline_path: str | Path) -> TimelineDataDict:
    """Load raw DAQ timestamps from Timeline.

    Extracts the timestamp for each sample in Timeline's DAQ recording. These timestamps
    are the common reference frame for all signals recorded by Timeline.

    Parameters
    ----------
    timeline_path : str or pathlib.Path
        Path to the ``Timeline.mat`` file containing Timeline's data.

    Returns
    -------
    dict
        Dictionary containing:

        - ``timestamps``: numpy.ndarray of raw DAQ timestamps in seconds.
        - ``input_channels``: list of dicts with information about each input channel.
        - ``daq_data``: numpy.ndarray of raw DAQ data samples.

    Examples
    --------
    >>> timestamps = load_timeline_timestamps("Timeline.mat")
    >>> # Compute DAQ sampling rate.
    >>> sampling_rate = 1.0 / np.median(np.diff(timestamps))
    """
    timeline_path = check_path(timeline_path, label="timeline_path", type="file")

    timeline_data = loadmat(str(timeline_path), squeeze_me=True, simplify_cells=True)

    return {
        "timestamps": timeline_data["Timeline"]["rawDAQTimestamps"],
        "input_channels": timeline_data["Timeline"]["hw"]["inputs"],
        "daq_data": timeline_data["Timeline"]["rawDAQData"],
    }


def load_iq_block_times(timeline_path: str | Path) -> npt.NDArray[np.floating]:
    """Load beamformed IQ block onset times from Timeline.

    Extracts the timing of each IQ acquisition block from the Timeline recording. Using
    the standard EchoFrame sequence, each TTL pulse corresponds to the start of an
    acquisition block.

    Parameters
    ----------
    timeline_path : str or pathlib.Path
        Path to the ``Timeline.mat`` file containing Timeline's data.

    Returns
    -------
    numpy.ndarray
        TTL onset times in seconds (Timeline reference frame). The length of this array
        corresponds to the number of IQ blocks acquired.

    Notes
    -----
    - Both EchoFrame and AUTC systems use one TTL pulse per block.
    - Single-sample TTL pulses are automatically filtered out as noise.

    Examples
    --------
    >>> block_times = load_iq_block_times("Timeline.mat")
    >>> # Compute mean block duration.
    >>> block_duration = np.mean(np.diff(block_times))
    >>> # Compute sampling rate.
    >>> sampling_rate = 1.0 / block_duration
    """
    timeline_data = load_timeline_data(timeline_path)
    timestamps = timeline_data["timestamps"]
    input_channels = timeline_data["input_channels"]
    daq_data = timeline_data["daq_data"]

    # Handle both single dict and list of dicts (scipy.io.loadmat behavior).
    if isinstance(input_channels, dict):
        input_channels = [input_channels]

    neural_frames_column = None
    for input_channel in input_channels:
        if input_channel["name"] == "neuralFrames":
            neural_frames_column = input_channel["arrayColumn"] - 1
            break
    if neural_frames_column is None:
        raise ValueError(
            "Could not find 'neuralFrames' channel in Timeline data inputs."
        )

    # Handle both 1D and 2D arrays (scipy.io.loadmat squeezes single-column data).
    if daq_data.ndim == 1:
        ttl_signal = daq_data
    else:
        ttl_signal = daq_data[:, neural_frames_column]

    ttl_signal = _remove_single_datapoint_onsets(ttl_signal)

    block_times = _ttl_to_times(timestamps, ttl_signal)

    return block_times
