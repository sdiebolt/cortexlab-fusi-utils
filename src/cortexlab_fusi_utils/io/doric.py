"""Load and preprocess Doric fiber photometry recordings (.doric format)."""

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import binned_statistic

from .timeline import load_timeline_data
from .utils import check_path


@dataclass
class _DoricRecording:
    """Raw signals loaded from a .doric HDF5 file.

    All signal dicts map channel name → 1-D numpy array, sampled on ``time``.
    """

    file_path: Path
    time: npt.NDArray[np.floating]
    analog_signals: dict[str, npt.NDArray[np.floating]]
    led_outputs: dict[str, npt.NDArray[np.floating]] = field(default_factory=dict)
    digital_signals: dict[str, npt.NDArray[np.floating]] = field(default_factory=dict)

    def slice(self, mask: npt.NDArray[np.bool_]) -> "_DoricRecording":
        """Return a masked view of the recording.

        Parameters
        ----------
        mask : (n_samples,) numpy.ndarray of bool
            Boolean mask applied to the shared time vector and every stored
            signal array.

        Returns
        -------
        _DoricRecording
            New recording containing only the samples where ``mask`` is True.
        """
        return _DoricRecording(
            file_path=self.file_path,
            time=self.time[mask],
            analog_signals={k: v[mask] for k, v in self.analog_signals.items()},
            led_outputs={k: v[mask] for k, v in self.led_outputs.items()},
            digital_signals={k: v[mask] for k, v in self.digital_signals.items()},
        )

    def get_led(self, name: str) -> npt.NDArray[np.floating]:
        """Return an LED control trace by name.

        Parameters
        ----------
        name : str
            LED channel name.

        Returns
        -------
        numpy.ndarray
            LED control signal.

        Raises
        ------
        KeyError
            If ``name`` is not present in either ``led_outputs`` or
            ``digital_signals``.
        """
        if name in self.led_outputs:
            return self.led_outputs[name]
        if name in self.digital_signals:
            return self.digital_signals[name]
        available = {
            "AnalogOut": list(self.led_outputs.keys()),
            "DigitalIO": list(self.digital_signals.keys()),
        }
        raise KeyError(
            f"LED signal '{name}' not found. Available channels: {available}."
        )


def _load_doric_raw(file_path: Path) -> _DoricRecording:
    """Load raw Doric signals from disk.

    Parameters
    ----------
    file_path : pathlib.Path
        Path to the ``.doric`` HDF5 recording.

    Returns
    -------
    _DoricRecording
        Recording containing the shared time vector together with analog,
        analog-output, and digital channels extracted from the first available
        Doric signal series.

    Raises
    ------
    KeyError
        If the expected Doric HDF5 group structure is missing.
    ValueError
        If no analog input time vector is found.
    """
    analog_signals: dict[str, npt.NDArray[np.floating]] = {}
    led_outputs: dict[str, npt.NDArray[np.floating]] = {}
    digital_signals: dict[str, npt.NDArray[np.floating]] = {}
    time_vector: npt.NDArray[np.floating] | None = None

    with h5py.File(file_path, "r") as f:
        try:
            data_acquisition = cast(Any, f)["DataAcquisition"]
            fp_console = cast(Any, data_acquisition)["FPConsole"]
            data_acq_group = fp_console["Signals"]
            if not isinstance(data_acq_group, h5py.Group):
                raise KeyError("DataAcquisition/FPConsole/Signals is not a Group.")

            series_keys = [k for k in data_acq_group.keys() if k.startswith("Series")]
            if not series_keys:
                raise KeyError("No Series found in DataAcquisition/FPConsole/Signals.")

            series_item = data_acq_group[series_keys[0]]
            if not isinstance(series_item, h5py.Group):
                raise KeyError(f"{series_keys[0]} is not a Group.")
            series = series_item

            if "AnalogIn" in series:
                analog_in_item = series["AnalogIn"]
                if not isinstance(analog_in_item, h5py.Group):
                    raise KeyError("AnalogIn is not a Group.")
                for signal_name in analog_in_item.keys():
                    if signal_name == "Time":
                        time_vector = np.array(analog_in_item["Time"])
                    else:
                        analog_signals[signal_name] = np.array(
                            analog_in_item[signal_name]
                        )

            if "AnalogOut" in series:
                analog_out_item = series["AnalogOut"]
                if not isinstance(analog_out_item, h5py.Group):
                    raise KeyError("AnalogOut is not a Group.")
                for signal_name in analog_out_item.keys():
                    if signal_name != "Time":
                        led_outputs[signal_name] = np.array(
                            analog_out_item[signal_name]
                        )

            if "DigitalIO" in series:
                digital_io_item = series["DigitalIO"]
                if not isinstance(digital_io_item, h5py.Group):
                    raise KeyError("DigitalIO is not a Group.")
                for signal_name in digital_io_item.keys():
                    if signal_name != "Time":
                        digital_signals[signal_name] = np.array(
                            digital_io_item[signal_name]
                        )

        except KeyError as e:
            raise KeyError(
                f"Expected data structure not found in {file_path}. Missing key: {e}."
            ) from e

    if time_vector is None:
        raise ValueError(f"No time vector found in {file_path}.")

    return _DoricRecording(
        file_path=file_path,
        time=time_vector,
        analog_signals=analog_signals,
        led_outputs=led_outputs,
        digital_signals=digital_signals,
    )


def _try_align_vectors(
    t1: npt.NDArray[np.floating],
    t2: npt.NDArray[np.floating],
    diff_thresh: float | None = None,
    rev_time: bool = False,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Align two vectors of sync-pulse times, handling missed or extra pulses.

    Iteratively removes mismatched points until the two series align. Attempts
    a reverse pass automatically if the forward pass fails.

    Parameters
    ----------
    t1 : numpy.ndarray
        First set of timepoints.
    t2 : numpy.ndarray
        Second set of timepoints.
    diff_thresh : float, optional
        Minimum inter-point interval difference to be considered an error. If not
        provided, estimated automatically from the data.
    rev_time : bool, default: False
        Whether to reverse timepoints before analysis. Used internally for the
        recursive reverse-pass retry.

    Returns
    -------
    t1_corrected : numpy.ndarray
        First corrected set of timepoints.
    t2_corrected : numpy.ndarray
        Second corrected set of timepoints.

    Raises
    ------
    ValueError
        If alignment fails in both forward and reverse passes.
    """
    t1_orig = t1.copy()
    t2_orig = t2.copy()

    t1_diff = np.diff(t1)
    t2_diff = np.diff(t2)

    max_loops = min(round(len(t1_diff) * 0.025), 450) + 50

    if diff_thresh is None:
        dist = np.abs(np.subtract.outer(t1_diff, t2_diff)).min(axis=1)
        diff_thresh = max(min(0.2, 20 * float(np.median(dist))), 0.1)

    if rev_time:
        t1 = -1 * (np.flip(t1 - t1_orig[-1]))
        t2 = -1 * (np.flip(t2 - t2_orig[-1]))

    buff = min(10, len(t1_diff) // 4, len(t2_diff) // 4)

    if buff >= 2:
        offset_test = np.array(
            [
                [
                    np.sum(
                        np.abs(
                            t1_diff[np.arange(buff + 1, buff * 2) + x]
                            - t2_diff[(buff + 1) : (buff * 2)]
                        )
                    ),
                    x,
                ]
                for x in range(-buff, buff + 1)
            ]
        )
        initial_offset = int(offset_test[offset_test[:, 0].argmin(), 1])
    else:
        initial_offset = 0

    if initial_offset < 0:
        t2 = t2[abs(initial_offset) :]
    elif initial_offset > 0:
        t1 = t1[initial_offset:]

    min_len = min(len(t1), len(t2))
    compare_vect = np.vstack([t1[:min_len] - t1[0], t2[:min_len] - t2[0]]).T
    loop_number = 0
    err_reached = False

    while (
        np.any(np.abs(np.diff(np.diff(compare_vect, axis=1))) > diff_thresh)
        and not err_reached
    ):
        err_point = int(
            np.where(np.abs(np.diff(np.diff(compare_vect, axis=1))) > diff_thresh)[0][0]
        )

        err_size = max(
            np.diff(t2[err_point : err_point + 2])[0],
            np.diff(t1[err_point : err_point + 2])[0],
        )

        if (
            np.diff(t2[err_point : err_point + 2])[0]
            < np.diff(t1[err_point : err_point + 2])[0]
        ):
            end_err_candidates = np.where(
                t2[err_point + 1 :] - t2[err_point] > (err_size - diff_thresh)
            )[0]
            end_err = (
                max(end_err_candidates[0] - 1, 1) if len(end_err_candidates) else 1
            )
            t2 = np.delete(t2, range(err_point + 1, err_point + 1 + end_err))
        else:
            end_err_candidates = np.where(
                t1[err_point + 1 :] - t1[err_point] > (err_size - diff_thresh)
            )[0]
            end_err = (
                max(end_err_candidates[0] - 1, 1) if len(end_err_candidates) else 1
            )
            t1 = np.delete(t1, range(err_point + 1, err_point + 1 + end_err))

        t2 = np.delete(t2, range(max(err_point - 1, 0), min(err_point + 1, len(t2))))
        t1 = np.delete(t1, range(max(err_point - 1, 0), min(err_point + 1, len(t1))))

        min_len = min(len(t1), len(t2))
        compare_vect = np.vstack([t1[:min_len] - t1[0], t2[:min_len] - t2[0]]).T

        loop_number += 1
        if loop_number > max_loops:
            if not rev_time:
                warnings.warn(
                    "Alignment issue. Attempting to reverse and correct.",
                    UserWarning,
                    stacklevel=2,
                )
                t1, t2 = _try_align_vectors(t1_orig, t2_orig, None, True)
                err_reached = True
            else:
                raise ValueError(
                    "Critical alignment error: cannot align flipper signals "
                    "between Doric and Timeline even after reverse pass."
                )

    t1_corrected = t1[:min_len]
    t2_corrected = t2[:min_len]

    if rev_time:
        t1_corrected = (np.flip(t1_corrected) * -1) + t1_orig[-1]
        t2_corrected = (np.flip(t2_corrected) * -1) + t2_orig[-1]

    return t1_corrected, t2_corrected


def _align_recording_to_timeline(
    recording: _DoricRecording,
    timeline_path: str | Path,
    flipper_signal_name: str,
    flipper_channel_name: str,
) -> _DoricRecording:
    """Align a Doric recording to Timeline timestamps.

    Parameters
    ----------
    recording : _DoricRecording
        Recording loaded from a Doric file.
    timeline_path : str or pathlib.Path
        Path to the corresponding ``Timeline.mat`` file.
    flipper_signal_name : str
        Name of the Doric digital channel carrying the shared flipper sync.
    flipper_channel_name : str
        Name of the Timeline input channel carrying the same sync signal.

    Returns
    -------
    _DoricRecording
        New recording whose timestamps are mapped into the Timeline reference
        frame. All signals are trimmed to the valid overlap interval.

    Raises
    ------
    ValueError
        If the Doric flipper signal is missing.
    KeyError
        If the Timeline flipper channel cannot be found.

    Warns
    -----
    UserWarning
        If Doric and Timeline flipper pulse counts differ and heuristic
        alignment is required.
    """
    if flipper_signal_name not in recording.digital_signals:
        raise ValueError(
            f"Flipper signal '{flipper_signal_name}' not found in digital_signals. "
            f"Available channels: {list(recording.digital_signals.keys())}."
        )

    flipper_doric = recording.digital_signals[flipper_signal_name]

    timeline_data = load_timeline_data(
        check_path(timeline_path, label="timeline_path", type="file")
    )
    timestamps = timeline_data["timestamps"]
    input_channels = timeline_data["input_channels"]
    daq_data = timeline_data["daq_data"]

    if isinstance(input_channels, dict):
        input_channels = [input_channels]

    flipper_column = None
    for ch in input_channels:
        if ch["name"] == flipper_channel_name:
            flipper_column = ch["arrayColumn"] - 1
            break

    if flipper_column is None:
        raise KeyError(
            f"Could not find '{flipper_channel_name}' channel in Timeline data inputs."
        )

    flipper_timeline_raw = (
        daq_data if daq_data.ndim == 1 else daq_data[:, flipper_column]
    )
    threshold = (
        float(flipper_timeline_raw.min()) + float(flipper_timeline_raw.max())
    ) / 2
    flipper_timeline = (flipper_timeline_raw > threshold).astype(np.float64)

    switches_timeline = np.where(np.diff(flipper_timeline) > 0)[0]
    switches_doric = np.where(np.diff(flipper_doric) > 0)[0]

    n_mismatch = len(switches_doric) - len(switches_timeline)
    if n_mismatch != 0:
        warnings.warn(
            f"Flipper switch count mismatch between Doric ({len(switches_doric)}) and "
            f"Timeline ({len(switches_timeline)}). Attempting to align...",
            UserWarning,
            stacklevel=3,
        )
        if n_mismatch > 0:
            switches_doric = switches_doric[-len(switches_timeline) :]
        else:
            if len(switches_doric) > 1 and len(switches_timeline) > abs(n_mismatch):
                ratio = np.diff(switches_timeline)[0] / np.diff(switches_doric)[0]
                # n_mismatch is negative here, so [:n_mismatch] trims the last
                # abs(n_mismatch) elements — equivalent to [:len(switches_doric)-1].
                bad_idx_candidates = np.where(
                    np.diff(switches_doric) * ratio
                    - np.diff(switches_timeline)[:n_mismatch]
                    > 10
                )[0]
                if len(bad_idx_candidates) > 0:
                    switches_timeline = np.delete(
                        switches_timeline, bad_idx_candidates[0]
                    )

    switches_doric_corr, switches_timeline_corr = _try_align_vectors(
        recording.time[switches_doric], timestamps[switches_timeline]
    )

    time_in_timeline: npt.NDArray[np.floating] = np.interp(
        recording.time,
        switches_doric_corr,
        switches_timeline_corr,
        left=np.nan,
        right=np.nan,
    )

    valid = ~np.isnan(time_in_timeline)
    return _DoricRecording(
        file_path=recording.file_path,
        time=time_in_timeline[valid],
        analog_signals={k: v[valid] for k, v in recording.analog_signals.items()},
        led_outputs={k: v[valid] for k, v in recording.led_outputs.items()},
        digital_signals={k: v[valid] for k, v in recording.digital_signals.items()},
    )


def _detect_led_onsets_offsets(
    led_signal: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Return onset and offset indices for an LED control signal.

    Parameters
    ----------
    led_signal : (n_samples,) numpy.ndarray
        LED control trace.

    Returns
    -------
    onsets : numpy.ndarray of int
        Indices of rising edges.
    offsets : numpy.ndarray of int
        Indices of falling edges.
    """
    led_binary = np.round(led_signal)
    diff_signal = np.insert(np.diff(led_binary), 0, 0)
    onsets = np.where(diff_signal == 1)[0]
    offsets = np.where(diff_signal == -1)[0]
    return onsets, offsets


def _demultiplex_signals(
    raw_signal: npt.NDArray[np.floating],
    time: npt.NDArray[np.floating],
    led_465: npt.NDArray[np.floating],
    led_405: npt.NDArray[np.floating],
    delay_start: int = 0,
    delay_end: int = 0,
) -> tuple[
    npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]
]:
    """Separate a multiplexed photometry signal into 465 nm and 405 nm channels.

    For each LED-on period, computes the mean detector value within the window
    ``[onset + delay_start, offset + delay_end)`` and assigns it to the
    corresponding channel. The center timestamp of each 465 nm period is used as
    the time coordinate for both channels.

    Parameters
    ----------
    raw_signal : numpy.ndarray
        Raw detector output (multiplexed).
    time : numpy.ndarray
        Timestamps corresponding to ``raw_signal``.
    led_465 : numpy.ndarray
        Control signal for the 465 nm LED.
    led_405 : numpy.ndarray
        Control signal for the 405 nm LED.
    delay_start : int, default: 0
        Samples to skip after each LED onset (compensates for hardware lag).
    delay_end : int, default: 0
        Samples to extend past each LED offset.

    Returns
    -------
    time_demux : (n_samples,) numpy.ndarray
        Center timestamp of each 465 nm LED period.
    signal_465 : (n_samples,) numpy.ndarray
        Mean detector value during each 465 nm period.
    signal_405 : (n_samples,) numpy.ndarray
        Mean detector value during each 405 nm period.

    Raises
    ------
    ValueError
        If no valid LED transitions are found in either control signal.
    """
    onsets_465, offsets_465 = _detect_led_onsets_offsets(led_465)
    onsets_405, offsets_405 = _detect_led_onsets_offsets(led_405)

    # If the first offset precedes the first onset, the signal started mid-pulse —
    # discard the incomplete leading offset.
    if len(offsets_465) > 0 and len(onsets_465) > 0 and offsets_465[0] < onsets_465[0]:
        offsets_465 = offsets_465[1:]
    if len(offsets_405) > 0 and len(onsets_405) > 0 and offsets_405[0] < onsets_405[0]:
        offsets_405 = offsets_405[1:]

    # Trim each channel's onsets/offsets to a matched pair, then truncate both
    # channels to the same count. Handling each pair independently before the
    # cross-channel truncation is more robust to asymmetric edge-count mismatches.
    n_465 = min(len(onsets_465), len(offsets_465))
    n_405 = min(len(onsets_405), len(offsets_405))
    onsets_465 = onsets_465[:n_465]
    offsets_465 = offsets_465[:n_465]
    onsets_405 = onsets_405[:n_405]
    offsets_405 = offsets_405[:n_405]

    n = min(n_465, n_405)
    onsets_465 = onsets_465[:n]
    offsets_465 = offsets_465[:n]
    onsets_405 = onsets_405[:n]
    offsets_405 = offsets_405[:n]

    if n == 0:
        raise ValueError(
            "No valid LED transitions found. Check that LED signals are present "
            "and Timeline alignment is correct."
        )

    def _window_means(
        onsets: npt.NDArray[np.intp], offsets: npt.NDArray[np.intp]
    ) -> npt.NDArray[np.floating]:
        return np.array(
            [
                np.nanmean(raw_signal[(on + delay_start) : (off + delay_end)])
                if (off + delay_end) > (on + delay_start)
                else np.nan
                for on, off in zip(onsets, offsets)
            ]
        )

    signal_465 = _window_means(onsets_465, offsets_465)
    signal_405 = _window_means(onsets_405, offsets_405)
    time_demux = np.array(
        [np.nanmean(time[on:off]) for on, off in zip(onsets_465, offsets_465)]
    )

    # Drop samples where either channel is NaN to keep both arrays aligned.
    valid = ~(np.isnan(signal_465) | np.isnan(signal_405))
    return time_demux[valid], signal_465[valid], signal_405[valid]


def _fill_nans(signal: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Fill NaN values in a one-dimensional signal by linear interpolation.

    Parameters
    ----------
    signal : (n_samples,) numpy.ndarray
        Input signal that may contain NaN values.

    Returns
    -------
    (n_samples,) numpy.ndarray
        Copy of ``signal`` with NaNs replaced by linearly interpolated values.
    """
    nans = np.isnan(signal)
    if not np.any(nans):
        return signal
    filled = signal.copy()
    valid_idx = np.where(~nans)[0]
    invalid_idx = np.where(nans)[0]
    filled[invalid_idx] = np.interp(invalid_idx, valid_idx, signal[valid_idx])
    return filled


def _double_exponential(
    t: npt.NDArray[np.floating],
    const: float,
    amp_fast: float,
    amp_slow: float,
    tau_slow: float,
    tau_multiplier: float,
    lin: float,
) -> npt.NDArray[np.floating]:
    """Evaluate the double-exponential photobleaching model.

    Parameters
    ----------
    t : numpy.ndarray
        Time vector.
    const : float
        Constant baseline offset.
    amp_fast : float
        Amplitude of the fast exponential component.
    amp_slow : float
        Amplitude of the slow exponential component.
    tau_slow : float
        Time constant of the slow exponential component.
    tau_multiplier : float
        Multiplicative factor used to derive the fast time constant from
        ``tau_slow``.
    lin : float
        Linear trend coefficient.

    Returns
    -------
    numpy.ndarray
        Modeled baseline evaluated at ``t``.
    """
    tau_fast = tau_slow * tau_multiplier
    return (
        const
        + amp_slow * np.exp(-t / tau_slow)
        + amp_fast * np.exp(-t / tau_fast)
        + lin * t
    )


def _correct_photobleaching(
    signal: npt.NDArray[np.floating],
    time: npt.NDArray[np.floating],
    artifact_threshold: float = 5.0,
) -> npt.NDArray[np.floating]:
    """Subtract a double-exponential photobleaching baseline from a signal.

    Parameters
    ----------
    signal : numpy.ndarray
        Raw demultiplexed signal.
    time : numpy.ndarray
        Timestamps for ``signal``.
    artifact_threshold : float, default: 5.0
        Large jumps exceeding this many standard deviations of the signal
        derivative are replaced by interpolated values before fitting.

    Returns
    -------
    numpy.ndarray
        Photobleaching-corrected signal. If the exponential fit does not
        converge, a warning is issued and the original signal is returned.
    """
    corrected = signal.copy()

    diff = np.insert(np.diff(corrected), 0, 0)
    artifact_mask = diff > artifact_threshold * np.std(diff)
    if np.any(artifact_mask):
        corrected[artifact_mask] = np.nan
        corrected = _fill_nans(corrected)

    max_sig = float(np.max(corrected))
    p0 = [max_sig / 2, max_sig / 4, max_sig / 4, 3600, 0.5, 0]
    bounds = ([0, 0, 0, 600, 0, -1], [max_sig, max_sig, max_sig, 36000, 1, 1])

    try:
        params, _ = curve_fit(
            _double_exponential, time, corrected, p0=p0, bounds=bounds, maxfev=1000
        )
        corrected -= _double_exponential(time, *params)
    except RuntimeError:
        warnings.warn(
            "Photobleaching correction failed: double exponential fit did not "
            "converge. Returning signal without photobleaching correction.",
            UserWarning,
            stacklevel=2,
        )

    return corrected


def load_doric(
    file_path: str | Path,
    signal_name: str,
    timeline_path: str | Path,
    led_465_name: str = "AOUT01",
    led_405_name: str = "AOUT02",
    flipper_signal_name: str = "DIO01",
    flipper_channel_name: str = "flipper",
    delay_start: int = 0,
    delay_end: int = 0,
    correct_photobleaching: bool = True,
    discard_initial_duration: float = 0.0,
    target_times: npt.NDArray[np.floating] | None = None,
) -> pd.DataFrame:
    """Load and preprocess a Doric fiber photometry recording.

    Runs the complete preprocessing pipeline:

    1. **Load** raw signals from the ``.doric`` HDF5 file.
    2. **Align to Timeline** — maps Doric timestamps to the Rigbox Timeline
       reference frame using a shared TTL sync signal (flipper).
    3. **Discard initial duration** (optional) — removes the leading segment of
       the Timeline-aligned recording (e.g., to avoid LED switch-on artefacts).
       Performed after alignment so that all flipper pulses are available during
       the alignment step.
    4. **Demultiplex** — separates the raw multiplexed detector output into the
       465 nm (calcium-sensitive) and 405 nm (isosbestic control) channels based
       on the LED control signals.
    5. **Correct photobleaching** (optional) — fits and subtracts a double
       exponential baseline from each channel.
    6. **Bin to target times** (optional) — averages each channel into bins
       centred on ``target_times`` (e.g., fUSI block times).

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to the ``.doric`` file.
    signal_name : str
        Name of the analog input channel to preprocess (e.g., ``"AIN01"``).
    timeline_path : str or pathlib.Path
        Path to the ``session_Timeline.mat`` file. Signals are aligned to the
        Timeline reference frame before demultiplexing.
    led_465_name : str, default: ``"AOUT01"``
        Name of the 465 nm LED control signal. Looked up first in AnalogOut,
        then in DigitalIO.
    led_405_name : str, default: ``"AOUT02"``
        Name of the 405 nm LED control signal.
    flipper_signal_name : str, default: ``"DIO01"``
        Digital channel in the Doric file that carries the flipper sync signal.
    flipper_channel_name : str, default: ``"flipper"``
        Name of the flipper channel in Timeline's ``hw.inputs`` list.
    delay_start : int, default: 0
        Samples to skip after each LED onset before averaging. Compensates for
        hardware transients at the start of each excitation period.
    delay_end : int, default: 0
        Samples to extend past each LED offset when averaging.
    correct_photobleaching : bool, default: True
        Whether to fit and subtract a double exponential photobleaching
        baseline from each channel after demultiplexing.
    discard_initial_duration : float, default: 0.0
        Seconds to discard from the start of the raw recording before Timeline
        alignment and demultiplexing. Useful for removing LED switch-on
        artefacts. Set to ``0.0`` to keep the full recording.
    target_times : (n_bins,) numpy.ndarray, optional
        Target timepoints for binning (e.g., fUSI block times from
        :func:`~cortexlab_fusi_utils.io.load_iq_block_times`). When provided,
        each channel is averaged within bins centred on these times. If
        ``None``, signals are returned at the native demultiplexed rate.

    Returns
    -------
    pandas.DataFrame
        DataFrame with a ``"time"``-named index and two columns:

        - ``signal_465``: preprocessed 465 nm (calcium-sensitive) channel.
        - ``signal_405``: preprocessed 405 nm (isosbestic control) channel.

        The index equals ``target_times`` when provided, otherwise the centre
        time of each 465 nm LED period.

    Raises
    ------
    FileNotFoundError
        If ``file_path`` does not exist.
    KeyError
        If ``signal_name``, ``led_465_name``, ``led_405_name``, or
        ``flipper_channel_name`` are not found in the file or Timeline data.
    ValueError
        If no LED transitions are found after alignment, or if the flipper
        signal is absent from the Doric file.

    Examples
    --------
    Load and bin to fUSI block times:

    >>> from cortexlab_fusi_utils.io import load_iq_block_times
    >>> block_times = load_iq_block_times("session_Timeline.mat")
    >>> df = load_doric(
    ...     "session.doric",
    ...     signal_name="AIN01",
    ...     timeline_path="session_Timeline.mat",
    ...     target_times=block_times,
    ... )
    >>> df["signal_465"]
    >>> df["signal_405"]

    Load at native demultiplexed rate without photobleaching correction:

    >>> df = load_doric(
    ...     "session.doric",
    ...     signal_name="AIN01",
    ...     timeline_path="session_Timeline.mat",
    ...     correct_photobleaching=False,
    ... )
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    recording = _load_doric_raw(file_path)

    if signal_name not in recording.analog_signals:
        raise KeyError(
            f"Signal '{signal_name}' not found. "
            f"Available: {list(recording.analog_signals.keys())}."
        )

    recording = _align_recording_to_timeline(
        recording,
        timeline_path,
        flipper_signal_name=flipper_signal_name,
        flipper_channel_name=flipper_channel_name,
    )

    # Discard the leading segment after Timeline alignment so that all flipper pulses
    # are available during alignment (avoiding switch-count mismatches). The discard
    # removes LED switch-on artefacts before demultiplexing and photobleaching
    # correction, which is the intended use case.
    if discard_initial_duration > 0.0:
        start_time = recording.time[0] + discard_initial_duration
        valid = recording.time >= start_time
        if not np.any(valid):
            raise ValueError(
                f"discard_initial_duration ({discard_initial_duration}s) exceeds "
                f"recording duration "
                f"({recording.time[-1] - recording.time[0]:.2f}s)."
            )
        recording = recording.slice(valid)

    raw_signal = recording.analog_signals[signal_name]
    led_465 = recording.get_led(led_465_name)
    led_405 = recording.get_led(led_405_name)

    time_demux, signal_465, signal_405 = _demultiplex_signals(
        raw_signal,
        recording.time,
        led_465,
        led_405,
        delay_start=delay_start,
        delay_end=delay_end,
    )

    if correct_photobleaching:
        signal_465 = _correct_photobleaching(signal_465, time_demux)
        signal_405 = _correct_photobleaching(signal_405, time_demux)

    if target_times is None:
        return pd.DataFrame(
            {"signal_465": signal_465, "signal_405": signal_405},
            index=pd.Index(time_demux, name="time"),
        )

    bin_width = float(np.median(np.diff(target_times)))
    bin_edges = np.append(
        target_times - bin_width / 2,
        target_times[-1] + bin_width / 2,
    )
    bin_edges_list = cast(Any, bin_edges.tolist())
    signal_465_binned = binned_statistic(
        time_demux, signal_465, statistic="mean", bins=cast(Any, bin_edges_list)
    ).statistic
    signal_405_binned = binned_statistic(
        time_demux, signal_405, statistic="mean", bins=cast(Any, bin_edges_list)
    ).statistic

    return pd.DataFrame(
        {"signal_465": signal_465_binned, "signal_405": signal_405_binned},
        index=pd.Index(target_times, name="time"),
    )
