"""Utilities for loading fUSI timing information from Timeline files.

This module provides functions to extract block timing information from fUSI recordings
synchronized using Timeline (part of Rigbox, see
https://cortex-lab.github.io/Rigbox/Timeline.html), which are specific to the Cortexlab
acquisition setup.
"""

from pathlib import Path
from typing import TypedDict

import imageio.v3 as iio
import numpy as np
import numpy.typing as npt
from scipy.io import loadmat

from .utils import check_path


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


def _get_channel_signal(
    input_channels: list[dict] | dict,
    daq_data: npt.NDArray[np.floating],
    channel_name: str,
) -> npt.NDArray[np.floating]:
    """Extract one named Timeline DAQ channel as a 1D float array.

    Parameters
    ----------
    input_channels : list of dict or dict
        Timeline channel metadata, typically from `Timeline.hw.inputs`.
    daq_data : numpy.ndarray
        Raw DAQ samples from `Timeline.rawDAQData`.
    channel_name : str
        Name of the requested Timeline channel.

    Returns
    -------
    numpy.ndarray
        1D signal for the requested channel.

    Raises
    ------
    ValueError
        If no channel with name `channel_name` is present in the Timeline input
        metadata.
    """
    if isinstance(input_channels, dict):
        input_channels = [input_channels]

    for input_channel in input_channels:
        if input_channel["name"] == channel_name:
            column_index = int(input_channel["arrayColumn"]) - 1
            if daq_data.ndim == 1:
                return np.asarray(daq_data, dtype=float)
            return np.asarray(daq_data[:, column_index], dtype=float)

    raise ValueError(
        f"Could not find '{channel_name}' channel in Timeline data inputs."
    )


def load_photodiode_transitions(
    timeline_path: str | Path,
    photo_diode_channel_name: str = "photoDiode",
    threshold: float = 0.0,
):
    """Load photodiode onset and offset transition times from Timeline.

    Parameters
    ----------
    timeline_path : str or pathlib.Path
        Path to the `Timeline.mat` file containing Timeline's data.
    photo_diode_channel_name : str, default: `"photoDiode"`
        Name of the channel in Timeline's `hw.inputs` list that carries the
        photodiode signal.
    threshold : float, default: 0.0
        Threshold applied after centering the photodiode trace by its median.

    Returns
    -------
    pandas.DataFrame
        One row per photodiode transition with columns:

        - `time`: transition time in seconds in the Timeline reference frame.
        - `event_type`: either `"onset"` or `"offset"`.
    """
    import pandas as pd

    timeline_data = load_timeline_data(timeline_path)
    timestamps = np.asarray(timeline_data["timestamps"], dtype=float)
    signal = _get_channel_signal(
        timeline_data["input_channels"],
        timeline_data["daq_data"],
        photo_diode_channel_name,
    )
    signal_binary = ((signal - np.median(signal)) > threshold).astype(float)
    transitions = np.diff(signal_binary)

    onset_indices = np.where(transitions > 0)[0] + 1
    offset_indices = np.where(transitions < 0)[0] + 1

    if (
        len(offset_indices) > 0
        and len(onset_indices) > 0
        and offset_indices[0] < onset_indices[0]
    ):
        offset_indices = offset_indices[1:]

    n_pairs = min(len(onset_indices), len(offset_indices))
    onset_indices = onset_indices[:n_pairs]
    offset_indices = offset_indices[:n_pairs]

    valid_pairs = offset_indices > onset_indices
    onset_indices = onset_indices[valid_pairs]
    offset_indices = offset_indices[valid_pairs]

    rows = [
        {"time": float(t), "event_type": "onset"} for t in timestamps[onset_indices]
    ] + [{"time": float(t), "event_type": "offset"} for t in timestamps[offset_indices]]

    if not rows:
        return pd.DataFrame(columns=["time", "event_type"])

    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def load_timeline_data(timeline_path: str | Path) -> TimelineDataDict:
    """Load raw DAQ timestamps from Timeline.

    Extracts the timestamp for each sample in Timeline's DAQ recording. These timestamps
    are the common reference frame for all signals recorded by Timeline.

    Parameters
    ----------
    timeline_path : str or pathlib.Path
        Path to the `Timeline.mat` file containing Timeline's data.

    Returns
    -------
    dict
        Dictionary containing:

        - `timestamps`: numpy.ndarray of raw DAQ timestamps in seconds.
        - `input_channels`: list of dicts with information about each input channel.
        - `daq_data`: numpy.ndarray of raw DAQ data samples.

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


def load_iq_block_times(
    timeline_path: str | Path,
    neural_frames_channel_name: str = "neuralFrames",
) -> npt.NDArray[np.floating]:
    """Load beamformed IQ block onset times from Timeline.

    Extracts the timing of each IQ acquisition block from the Timeline recording. Using
    the standard EchoFrame sequence, each TTL pulse corresponds to the start of an
    acquisition block.

    Parameters
    ----------
    timeline_path : str or pathlib.Path
        Path to the `Timeline.mat` file containing Timeline's data.
    neural_frames_channel_name : str, default: `"neuralFrames"`
        Name of the channel in Timeline's `hw.inputs` list that carries the
        neural frames TTL signal.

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

    ttl_signal = _get_channel_signal(
        input_channels, daq_data, neural_frames_channel_name
    )

    ttl_signal = _remove_single_datapoint_onsets(ttl_signal)

    block_times = _ttl_to_times(timestamps, ttl_signal)

    return block_times


def load_camera_frame_times(
    frame_times_path: str | Path,
    video_path: str | Path,
    timeline_path: str | Path,
    ratio_detection: float = 0.5,
    cam_sync_channel_name: str = "camSync",
) -> npt.NDArray[np.floating]:
    """Load camera frame times synchronized to Timeline.

    This function loads camera frame times from a frame times MAT file and synchronizes
    them to Timeline using blackout detection. The blackout is a brief period at the
    start of the session where all cameras are turned off to provide a synchronization
    marker.

    Parameters
    ----------
    frame_times_path : str or pathlib.Path
        Path to the `*_frameTimes.mat` file containing camera frame timestamps.
    video_path : str or pathlib.Path
        Path to the `.mj2` video file for blackout detection.
    timeline_path : str or pathlib.Path
        Path to the `Timeline.mat` file containing Timeline's data.
    ratio_detection : float, default: 0.5
        Intensity ratio threshold for blackout detection. Frames with mean intensity
        below `ratio_detection * reference_intensity` are considered part of the blackout.
    cam_sync_channel_name : str, default: `"camSync"`
        Name of the channel in Timeline's `hw.inputs` list that carries the
        camera sync signal.

    Returns
    -------
    numpy.ndarray
        Camera frame times in seconds (Timeline reference frame). The length of this
        array corresponds to the number of camera frames acquired.

    Raises
    ------
    FileNotFoundError
        If the frame times file, video file, or Timeline file is not found.
    ValueError
        If the blackout cannot be detected in the video or camSync channel is missing.

    Notes
    -----
    The synchronization process:

    1. Load raw camera frame times from the MAT file (preserving capture timing jitter).
    2. Detect the blackout frame in the video by finding when intensity drops.
    3. Load the experiment start time from the camSync channel in Timeline's DAQ data.
    4. Align camera times: `aligned_time = camera_time - camera_time[blackout] +
       timeline_start`.

    Examples
    --------
    >>> camera_times = load_camera_frame_times(
    ...     "2024-01-15_001_ALD020_eyeCamRight_frameTimes.mat",
    ...     "2024-01-15_001_ALD020_eyeCamRight.mj2",
    ...     "Timeline.mat"
    ... )
    >>> # Use these times to bin camera-based metrics to target times.
    >>> pupil_data = ...  # load pupil data
    >>> binned_pupil = binned_statistic(camera_times, pupil_data, bins=target_bins)
    """
    frame_times_path = check_path(
        frame_times_path, label="frame_times_path", type="file"
    )
    video_path = check_path(video_path, label="video_path", type="file")
    timeline_path = check_path(timeline_path, label="timeline_path", type="file")

    cam_times_data = loadmat(
        str(frame_times_path), squeeze_me=True, simplify_cells=True
    )
    cam_times = cam_times_data["softData"]["frameTime"]

    timeline_data = load_timeline_data(timeline_path)
    timestamps = timeline_data["timestamps"]

    daq_data = timeline_data["daq_data"]
    input_channels = timeline_data["input_channels"]

    cam_sync = _get_channel_signal(input_channels, daq_data, cam_sync_channel_name)

    # The start of the experiment is found in the camSync channel as the first
    # significant negative transition (large dip) corresponding to the blackout period.
    dips = np.insert(np.diff(cam_sync), 0, 0)
    start_indices = np.where(dips < -1)[0]
    if len(start_indices) == 0:
        raise ValueError("Could not detect experiment start in camSync signal.")
    start_idx = start_indices[0]
    start_time = timestamps[start_idx]

    try:
        with iio.imopen(video_path, "r", plugin="pyav") as video_file:
            props = video_file.properties()
            n_frames = props.n_images if props.n_images is not None else 9000

            frame_iter = video_file.iter()
            try:
                first_frame = next(frame_iter)  # type: ignore
            except StopIteration:
                raise ValueError(f"Could not read video file: {video_path}")

            ref_intensity = float(np.mean(first_frame))
            frame_count = 1
            intensity = ref_intensity

            # We limit to 9000 frames to avoid long processing times on very long
            # videos.
            max_frames = min(n_frames, 9000)
            for frame in frame_iter:
                if frame_count >= max_frames:
                    break

                intensity = float(np.mean(frame))
                if intensity <= ref_intensity * ratio_detection:
                    break

                frame_count += 1

            if frame_count >= max_frames:
                raise ValueError(f"Could not detect blackout in video {video_path}")

    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Error reading video file {video_path}: {e}")

    blackout_frame = frame_count - 1

    aligned_times = cam_times - cam_times[blackout_frame] + start_time

    return aligned_times
