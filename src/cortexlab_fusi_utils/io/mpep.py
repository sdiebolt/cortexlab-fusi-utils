"""Utilities for loading MPEP stimulus metadata and events.

This module provides functions to read MPEP UDP events recorded in Rigbox
Timeline files and to decode stimulus parameters from `Protocol.mat`.
"""

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .timeline import load_photodiode_transitions
from .utils import check_path


def _parse_udp_event(raw_event: Any) -> list[str]:
    """Split one raw MPEP UDP payload string into whitespace-delimited tokens.

    Parameters
    ----------
    raw_event : Any
        Raw event payload loaded from `Timeline.mpepUDPEvents`.

    Returns
    -------
    list of str
        Tokens extracted from `raw_event`, or an empty list when the payload is
        not a string.
    """
    if isinstance(raw_event, str):
        return raw_event.split()
    return []


def _as_scalar_int(value: Any, default: int = 0) -> int:
    """Convert one MATLAB-loaded scalar-like value to `int`.

    Parameters
    ----------
    value : Any
        Value loaded from a MATLAB file. This may already be a scalar Python
        value, a NumPy scalar, or an array-like object.
    default : int, default: 0
        Value returned when `value` is missing or empty.

    Returns
    -------
    int
        Integer scalar extracted from `value`, or `default` when conversion is
        not possible because the input is `None` or empty.
    """
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    return int(array.reshape(-1)[0])


def load_udp_events(timeline_path: str | Path) -> pd.DataFrame:
    """Load raw MPEP UDP events from Timeline.

    The `Timeline.mat` file stores UDP messages emitted by MPEP during the experiment.
    This function returns those messages as a table without trying to interpret stimulus
    epochs.

    Parameters
    ----------
    timeline_path : str or pathlib.Path
        Path to the `Timeline.mat` file containing Timeline's data.

    Returns
    -------
    pandas.DataFrame
        One row per UDP event with columns:

        - `time`: event time in seconds in the Timeline reference frame.
        - `event`: original raw UDP event string.
        - `event_type`: first whitespace-delimited token of `event`.
        - `tokens`: whitespace-tokenized version of `event`.
    """
    timeline_path = check_path(timeline_path, label="timeline_path", type="file")
    timeline_data = loadmat(str(timeline_path), squeeze_me=True, simplify_cells=True)
    timeline = timeline_data["Timeline"]

    raw_events = timeline.get("mpepUDPEvents", [])
    raw_times = timeline.get("mpepUDPTimes", [])

    if isinstance(raw_events, str):
        events = [raw_events]
    else:
        events = np.asarray(raw_events, dtype=object).ravel().tolist()
    times = np.asarray(raw_times, dtype=float).ravel().tolist()

    rows = []
    for raw_event, raw_time in zip(events, times, strict=False):
        tokens = _parse_udp_event(raw_event)
        rows.append(
            {
                "time": float(raw_time),
                "event": str(raw_event),
                "event_type": tokens[0] if tokens else pd.NA,
                "tokens": tokens,
            }
        )

    return pd.DataFrame(rows, columns=["time", "event", "event_type", "tokens"])


_EVENT_COLUMN_DESCRIPTIONS = {
    "onset": "Stimulus onset in seconds relative to the requested onset reference.",
    "duration": "Stimulus duration in seconds for the selected timing source.",
    "trial_type": "Stimulus index referenced by MPEP UDP events and `Protocol.mat`.",
    "block_repeat": "Within-experiment block or repeat index emitted by MPEP.",
    "stimulus_duration_code": "Raw duration code sent in the `StimStart` UDP message, typically in seconds × 10.",
    "timing_source": "Timing source used for `onset` and `duration` (`software` or `photodiode`).",
    "software_onset": "Stimulus onset inferred from MPEP `StimStart` UDP timing.",
    "software_duration": "Stimulus duration inferred from MPEP `StimStart`/`StimEnd` UDP timing.",
    "hardware_onset": "Stimulus onset refined using photodiode transitions from Timeline when available.",
    "hardware_duration": "Stimulus duration refined using photodiode transitions from Timeline when available.",
    "source_event": "Original `StimStart` UDP event string used to construct the row.",
}


def load_stimulus_protocol(protocol_path: str | Path) -> pd.DataFrame:
    """Load stimulus parameter definitions from an MPEP `Protocol.mat` file.

    MPEP writes one `Protocol.mat` file per experiment. It contains the xfile name,
    stimulus parameter matrix, parameter names and descriptions, and the presentation
    ordering metadata for the run.

    Parameters
    ----------
    protocol_path : str or pathlib.Path
        Path to the `Protocol.mat` file written by MPEP.

    Returns
    -------
    pandas.DataFrame
        One row per stimulus definition with columns:

        - `trial_type`: stimulus index as referenced by MPEP UDP events.
        - `xfile`: stimulus xfile name.
        - one column per entry in `Protocol.parnames`.

        The parameter columns keep the original names defined by the xfile.

    Notes
    -----
    The returned DataFrame stores additional metadata in `DataFrame.attrs`:
    `xfile`, `column_descriptions`, `animal`, `iseries`, `iexp`, `nrepeats`,
    and `seqnums`.
    """
    protocol_path = check_path(protocol_path, label="protocol_path", type="file")
    protocol_data = loadmat(str(protocol_path), squeeze_me=True, simplify_cells=True)
    protocol = protocol_data["Protocol"]

    xfile = str(protocol.get("xfile", ""))
    npars = _as_scalar_int(protocol.get("npars"))
    parnames = [
        str(name)
        for name in np.asarray(protocol.get("parnames", []), dtype=object)
        .ravel()
        .tolist()
    ]
    pardefs = [
        str(defn)
        for defn in np.asarray(protocol.get("pardefs", []), dtype=object)
        .ravel()
        .tolist()
    ]

    pars = np.asarray(protocol.get("pars", []), dtype=float)
    protocol_column_descriptions = {
        "trial_type": "Stimulus index referenced by MPEP UDP events and `Protocol.mat`.",
        "xfile": "Name of the MPEP xfile used to generate the stimulus definitions.",
        **dict(zip(parnames, pardefs, strict=False)),
    }

    if pars.size == 0 or npars == 0 or len(parnames) == 0:
        df = pd.DataFrame(columns=["trial_type", "xfile"])
        df.attrs.update(
            {
                "xfile": xfile,
                "column_descriptions": protocol_column_descriptions,
                "animal": protocol.get("animal"),
                "iseries": protocol.get("iseries"),
                "iexp": protocol.get("iexp"),
                "nrepeats": _as_scalar_int(protocol.get("nrepeats")),
                "seqnums": np.asarray(protocol.get("seqnums", [])),
            }
        )
        return df

    if pars.ndim == 1:
        pars = pars.reshape(npars, -1)
    elif pars.shape[0] != npars and pars.shape[1] == npars:
        pars = pars.T

    if pars.shape[0] != len(parnames):
        raise ValueError(
            "Protocol parameter matrix shape does not match parnames: "
            f"pars.shape={pars.shape}, n_parnames={len(parnames)}."
        )

    trial_types = [str(idx) for idx in range(1, pars.shape[1] + 1)]
    df = pd.DataFrame(pars.T, columns=parnames)
    df.insert(0, "xfile", xfile)
    df.insert(0, "trial_type", trial_types)

    seqnums = np.asarray(protocol.get("seqnums", []))
    if seqnums.ndim == 1:
        seqnums = seqnums.reshape(-1, 1)

    df.attrs.update(
        {
            "xfile": xfile,
            "column_descriptions": protocol_column_descriptions,
            "animal": protocol.get("animal"),
            "iseries": protocol.get("iseries"),
            "iexp": protocol.get("iexp"),
            "nrepeats": _as_scalar_int(protocol.get("nrepeats")),
            "seqnums": seqnums,
        }
    )
    return df


def load_stimulus_events(
    timeline_path: str | Path,
    *,
    protocol_path: str | Path | None = None,
    onset_reference_time: float = 0.0,
    timing_source: str = "auto",
    photo_diode_channel_name: str = "photoDiode",
    photodiode_pad_s: float = 1.0 / 60.0,
) -> pd.DataFrame:
    """Load matched MPEP stimulus epochs from Timeline UDP events.

    This function matches `StimStart` and `StimEnd` messages using the `(block_repeat,
    trial_type)` pair. When requested, stimulus timing is refined using Timeline
    photodiode transitions. When a `protocol_path` is provided, the resulting event
    table is augmented with the corresponding xfile parameter columns.

    Parameters
    ----------
    timeline_path : str or pathlib.Path
        Path to the `Timeline.mat` file containing Timeline's data.
    protocol_path : str or pathlib.Path, optional
        Path to the matching `Protocol.mat` file. When provided, stimulus parameter
        columns are merged into the returned event table.
    onset_reference_time : float, default: 0.0
        Reference time in seconds subtracted from each absolute stimulus onset.
        Use this to express onsets relative to another acquisition clock, e.g.
        the first fUSI sample time.
    timing_source : {"auto", "photodiode", "software"}, default: `"auto"`
        Timing source used for the returned `onset` and `duration` columns.
        `"auto"` prefers photodiode timing when available and falls back to
        software timing otherwise. `"photodiode"` requires successful
        photodiode matching. `"software"` uses only MPEP UDP timing.
    photo_diode_channel_name : str, default: `"photoDiode"`
        Name of the channel in Timeline's `hw.inputs` list that carries the
        photodiode signal.
    photodiode_pad_s : float, default: 1 / 60
        Small padding added around software start/end times when searching for
        matching photodiode transitions.

    Returns
    -------
    pandas.DataFrame
        One row per matched stimulus epoch with columns:

        - `onset`
        - `duration`
        - `trial_type`
        - `block_repeat`
        - `stimulus_duration_code`
        - `timing_source`
        - `software_onset`
        - `software_duration`
        - `hardware_onset`
        - `hardware_duration`
        - `source_event`
        - optional protocol-derived columns when `protocol_path` is provided.

        Column descriptions are available in `DataFrame.attrs["column_descriptions"]`.
        When `protocol_path` is provided, the xfile name is also stored in
        `DataFrame.attrs["xfile"]`.
    """
    valid_timing_sources = {"auto", "photodiode", "software"}
    if timing_source not in valid_timing_sources:
        raise ValueError(
            "timing_source must be one of "
            f"{sorted(valid_timing_sources)}, got {timing_source!r}."
        )

    base_columns = [
        "onset",
        "duration",
        "trial_type",
        "block_repeat",
        "stimulus_duration_code",
        "timing_source",
        "software_onset",
        "software_duration",
        "hardware_onset",
        "hardware_duration",
        "source_event",
    ]

    udp_events = load_udp_events(timeline_path)
    active_starts: defaultdict[tuple[str, str], list[tuple[float, str, str]]] = (
        defaultdict(list)
    )
    rows: list[dict[str, object]] = []

    photodiode_onsets = np.array([], dtype=float)
    photodiode_offsets = np.array([], dtype=float)
    if timing_source != "software":
        try:
            photodiode_transitions = load_photodiode_transitions(
                timeline_path,
                photo_diode_channel_name=photo_diode_channel_name,
            )
        except ValueError:
            if timing_source == "photodiode":
                raise
        else:
            photodiode_onsets = photodiode_transitions.loc[
                photodiode_transitions["event_type"] == "onset", "time"
            ].to_numpy(dtype=float)
            photodiode_offsets = photodiode_transitions.loc[
                photodiode_transitions["event_type"] == "offset", "time"
            ].to_numpy(dtype=float)
            if timing_source == "photodiode" and (
                len(photodiode_onsets) == 0 or len(photodiode_offsets) == 0
            ):
                raise ValueError("No photodiode transitions were found in Timeline.")

    for udp_event in udp_events.to_dict(orient="records"):
        tokens = udp_event["tokens"]
        if not tokens:
            continue

        tag = tokens[0]
        if tag == "StimStart" and len(tokens) >= 7:
            block_repeat = tokens[4]
            stimulus_id = tokens[5]
            stimulus_duration_code = tokens[6]
            key = (block_repeat, stimulus_id)
            active_starts[key].append(
                (
                    float(udp_event["time"]),
                    stimulus_duration_code,
                    str(udp_event["event"]),
                )
            )
            continue

        if tag == "StimEnd" and len(tokens) >= 6:
            block_repeat = tokens[4]
            stimulus_id = tokens[5]
            key = (block_repeat, stimulus_id)
            if not active_starts[key]:
                continue

            onset_abs, stimulus_duration_code, source_event = active_starts[key].pop(0)
            offset_abs = float(udp_event["time"])
            software_duration = offset_abs - onset_abs
            if software_duration <= 0:
                continue

            hardware_onset_abs = np.nan
            hardware_duration = np.nan
            used_timing_source = "software"
            selected_onset_abs = onset_abs
            selected_duration = software_duration

            if len(photodiode_onsets) > 0 and len(photodiode_offsets) > 0:
                onset_candidates = photodiode_onsets[
                    photodiode_onsets > (onset_abs - photodiode_pad_s)
                ]
                offset_candidates = photodiode_offsets[
                    photodiode_offsets < (offset_abs + photodiode_pad_s)
                ]
                if len(onset_candidates) > 0 and len(offset_candidates) > 0:
                    candidate_onset_abs = float(onset_candidates[0])
                    candidate_offsets_after_onset = offset_candidates[
                        offset_candidates > candidate_onset_abs
                    ]
                    if len(candidate_offsets_after_onset) > 0:
                        candidate_offset_abs = float(candidate_offsets_after_onset[-1])
                        if candidate_offset_abs > candidate_onset_abs:
                            hardware_onset_abs = candidate_onset_abs
                            hardware_duration = (
                                candidate_offset_abs - candidate_onset_abs
                            )

            if timing_source == "photodiode":
                if np.isnan(hardware_onset_abs) or np.isnan(hardware_duration):
                    raise ValueError(
                        "Could not match stimulus epoch to photodiode transitions: "
                        f"block_repeat={block_repeat}, trial_type={stimulus_id}."
                    )
                selected_onset_abs = hardware_onset_abs
                selected_duration = hardware_duration
                used_timing_source = "photodiode"
            elif timing_source == "auto" and not np.isnan(hardware_onset_abs):
                selected_onset_abs = hardware_onset_abs
                selected_duration = hardware_duration
                used_timing_source = "photodiode"

            rows.append(
                {
                    "onset": selected_onset_abs - onset_reference_time,
                    "duration": selected_duration,
                    "trial_type": stimulus_id,
                    "block_repeat": block_repeat,
                    "stimulus_duration_code": stimulus_duration_code,
                    "timing_source": used_timing_source,
                    "software_onset": onset_abs - onset_reference_time,
                    "software_duration": software_duration,
                    "hardware_onset": (
                        hardware_onset_abs - onset_reference_time
                        if not np.isnan(hardware_onset_abs)
                        else np.nan
                    ),
                    "hardware_duration": hardware_duration,
                    "source_event": source_event,
                }
            )

    if not rows:
        events = pd.DataFrame(columns=base_columns)
    else:
        events = (
            pd.DataFrame(rows, columns=base_columns)
            .sort_values("onset")
            .reset_index(drop=True)
        )

    events.attrs["column_descriptions"] = dict(_EVENT_COLUMN_DESCRIPTIONS)

    if protocol_path is None:
        return events

    protocol = load_stimulus_protocol(protocol_path)
    merged = events.merge(protocol, on="trial_type", how="left", sort=False)
    merged.attrs.update(protocol.attrs)
    merged.attrs["xfile"] = protocol.attrs.get("xfile")
    merged.attrs["column_descriptions"] = {
        **_EVENT_COLUMN_DESCRIPTIONS,
        **protocol.attrs.get("column_descriptions", {}),
    }

    protocol_columns = [column for column in protocol.columns if column != "trial_type"]
    return merged.loc[:, base_columns + protocol_columns]
