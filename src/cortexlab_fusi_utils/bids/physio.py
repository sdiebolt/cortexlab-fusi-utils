"""Physiology data conversion utilities."""

import gzip
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from cortexlab_fusi_utils.io import (
    compute_eye_movement,
    compute_whisking,
    load_eye_position,
    load_motion_svd,
    load_pupil_size,
    load_wheel_velocity,
)

from .io import (
    find_mot_svd,
    find_rotary_encoder,
    find_timeline_mat,
)


def save_physio_bids(
    data: np.ndarray,
    timestamps: np.ndarray,
    columns: list[str],
    output_path: Path,
    column_metadata: Optional[dict[str, dict]] = None,
) -> None:
    """Save physiological data to BIDS format (TSV.gz + JSON sidecar).

    Parameters
    ----------
    data : numpy.ndarray
        One- or two-dimensional array containing the physiological signals.
    timestamps : numpy.ndarray
        Sample timestamps in seconds.
    columns : list of str
        Column names for the physiological signals stored in `data`.
    output_path : pathlib.Path
        Output stem used to derive the `.tsv.gz` and `.json` files.
    column_metadata : dict of str to dict, optional
        Per-column metadata to merge into the JSON sidecar.
    """
    if data.ndim == 1:
        data = data[:, np.newaxis]

    data_with_time = np.column_stack([timestamps, data])
    tsv_path = output_path.with_suffix(".tsv.gz")
    with gzip.open(tsv_path, "wt", encoding="utf-8") as f:
        np.savetxt(f, data_with_time, delimiter="\t", fmt="%.10f")

    sampling_frequency = 1.0 / float(np.median(np.diff(timestamps)))
    all_columns = ["time"] + columns
    metadata: dict[str, Any] = {
        "SamplingFrequency": sampling_frequency,
        "StartTime": float(timestamps[0]),
        "Columns": all_columns,
        "time": {"Description": "Time in seconds for each sample", "Units": "s"},
    }
    if column_metadata:
        for col, col_meta in column_metadata.items():
            if col in columns:
                metadata[col] = col_meta

    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))


def convert_physio_session(
    animal: str,
    date: str,
    session: int,
    bids_stem: str,
    bids_root: Path,
    console: Optional[Any] = None,
) -> None:
    """Convert physiology data for one recording session to BIDS physio files.

    Parameters
    ----------
    animal : str
        Animal identifier.
    date : str
        Recording date in `YYYY-MM-DD` format.
    session : int
        Session number.
    bids_stem : str
        BIDS filename stem shared with the functional scan.
    bids_root : pathlib.Path
        Root of the output BIDS dataset.
    console : Any, optional
        Rich console for logging. If None, logging is disabled.
    """
    RichConsole: type | None = None
    try:
        from rich.console import Console

        RichConsole = Console
    except ImportError:
        pass

    if console is None and RichConsole is not None:
        console = RichConsole()

    def log(level: str, msg: str) -> None:
        """Log a coloured status message when a console is available.

        Parameters
        ----------
        level : str
            Status level used to choose the log colour.
        msg : str
            Message text to emit.
        """
        if console is None:
            return
        colors = {"error": "red", "skip": "dim", "green": "green", "warn": "yellow"}
        console.log(f"[{colors.get(level, '')}]{level}[/{colors.get(level, '')}] {msg}")

    try:
        timeline_path = find_timeline_mat(animal, date, session)
    except FileNotFoundError as e:
        log("error", f"physio {bids_stem}: {e}")
        return

    out_dir = bids_root / f"sub-{animal}" / "fusi"
    out_dir.mkdir(parents=True, exist_ok=True)

    wheel_timestamps: Optional[np.ndarray] = None
    wheel_velocity: Optional[np.ndarray] = None
    wheel_out = out_dir / f"{bids_stem}_recording-wheel_physio"
    wheel_already_exists = (
        wheel_out.with_suffix(".tsv.gz").exists()
        and wheel_out.with_suffix(".json").exists()
    )
    try:
        encoder_path = find_rotary_encoder(animal, date, session)
        wheel_df = load_wheel_velocity(
            rotary_encoder_path=encoder_path,
            timeline_path=timeline_path,
        )
        wheel_timestamps = wheel_df.index.to_numpy(dtype=float)
        wheel_velocity = wheel_df["wheel_velocity"].to_numpy()
        if wheel_already_exists:
            log("skip", f"{wheel_out.name}.{{tsv.gz,json}}")
        else:
            save_physio_bids(
                data=wheel_velocity,
                timestamps=wheel_timestamps,
                columns=["wheel_velocity"],
                output_path=wheel_out,
                column_metadata={
                    "wheel_velocity": {
                        "Description": "Wheel velocity from rotary encoder.",
                        "Units": "cm/s",
                    }
                },
            )
            log("green", f"physio {wheel_out.name}.{{tsv.gz,json}}")
    except FileNotFoundError:
        log("skip", f"{bids_stem} wheel: rotary encoder not found")

    try:
        mot_svd_path = find_mot_svd(animal, date, session)
    except FileNotFoundError:
        log("skip", f"{bids_stem} eye/whisking: motSVD not found")
        return

    with np.load(mot_svd_path, allow_pickle=True) as npz:
        mot_svd_keys = set(npz.files)

    eye_out = out_dir / f"{bids_stem}_recording-eye_physio"
    if (
        eye_out.with_suffix(".tsv.gz").exists()
        and eye_out.with_suffix(".json").exists()
    ):
        log("skip", f"{eye_out.name}.{{tsv.gz,json}}")
        eye_timestamps = None
    else:
        eye_timestamps: Optional[np.ndarray] = None
        eye_data_columns = []
        eye_column_names: list[str] = []
        eye_column_metadata: dict[str, dict] = {}

        try:
            if "pupil_pos" in mot_svd_keys:
                eye_pos_df = load_eye_position(
                    camera_file_path=mot_svd_path,
                    timeline_path=timeline_path,
                )
                eye_timestamps = eye_pos_df.index.to_numpy(dtype=float)
                eye_position = eye_pos_df[["x", "y"]].to_numpy()
                eye_dt = float(np.median(np.diff(eye_timestamps)))
                eye_movement = compute_eye_movement(
                    eye_position=eye_position, dt=eye_dt
                )
                eye_data_columns.append(eye_movement)
                eye_column_names.append("eye_movement")
                eye_column_metadata["eye_movement"] = {
                    "Description": "Eye movement speed computed from pupil position changes.",
                    "Units": "pixels/s",
                }

            if "pupil_size" in mot_svd_keys:
                pupil_df = load_pupil_size(
                    camera_file_path=mot_svd_path,
                    timeline_path=timeline_path,
                    normalize_by_median=True,
                )
                pupil_timestamps = pupil_df.index.to_numpy(dtype=float)
                if eye_timestamps is None:
                    eye_timestamps = pupil_timestamps
                eye_data_columns.append(pupil_df["pupil_size"].to_numpy())
                eye_column_names.append("pupil_size")
                eye_column_metadata["pupil_size"] = {
                    "Description": "Pupil area normalised by the session median.",
                    "Units": "a.u.",
                }
        except ValueError as e:
            log("skip", f"{bids_stem} eye: {e}")
            eye_column_names = []

        if eye_column_names and eye_timestamps is not None:
            save_physio_bids(
                data=np.column_stack(eye_data_columns)
                if len(eye_data_columns) > 1
                else eye_data_columns[0],
                timestamps=eye_timestamps,
                columns=eye_column_names,
                output_path=eye_out,
                column_metadata=eye_column_metadata,
            )
            log("green", f"physio {eye_out.name}.{{tsv.gz,json}}")
        elif (
            not eye_column_names
            and "pupil_pos" not in mot_svd_keys
            and "pupil_size" not in mot_svd_keys
        ):
            log("skip", f"{bids_stem} eye: motSVD has no pupil_pos or pupil_size keys")

    whisking_out = out_dir / f"{bids_stem}_recording-whisking_physio"
    if (
        whisking_out.with_suffix(".tsv.gz").exists()
        and whisking_out.with_suffix(".json").exists()
    ):
        log("skip", f"{whisking_out.name}.{{tsv.gz,json}}")
    elif "motion_tc" not in mot_svd_keys:
        log("skip", f"{bids_stem} whisking: no motion_tc in motSVD")
    else:
        try:
            motion_df = load_motion_svd(
                camera_file_path=mot_svd_path,
                timeline_path=timeline_path,
            )
            motion_timestamps = motion_df.index.to_numpy(dtype=float)
            motion_svd = motion_df.to_numpy()
            motion_dt = float(np.median(np.diff(motion_timestamps)))

            wheel_velocity_resampled: Optional[np.ndarray] = None
            if wheel_timestamps is not None and wheel_velocity is not None:
                wheel_velocity_resampled = np.interp(
                    motion_timestamps, wheel_timestamps, wheel_velocity
                )

            whisking = compute_whisking(
                motion_svd=motion_svd,
                wheel_velocity=wheel_velocity_resampled,
                sampling_rate=1.0 / motion_dt,
            )
            save_physio_bids(
                data=whisking,
                timestamps=motion_timestamps,
                columns=["whisking"],
                output_path=whisking_out,
                column_metadata={
                    "whisking": {
                        "Description": (
                            "Whisking amplitude estimated from motion SVD "
                            "and wheel velocity."
                        ),
                        "Units": "a.u.",
                    }
                },
            )
            log("green", f"physio {whisking_out.name}.{{tsv.gz,json}}")
        except ValueError as e:
            log("skip", f"{bids_stem} whisking: {e}")
