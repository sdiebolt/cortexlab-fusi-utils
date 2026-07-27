"""Physiology data conversion utilities."""

import gzip
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import signal as scipy_signal

from cortexlab_fusi_utils.behavior import compute_eye_movement
from cortexlab_fusi_utils.io import (
    load_eye_position,
    load_motion_svd,
    load_pupil_size,
    load_wheel_velocity,
)

from .io import (
    RecordingLocator,
    find_mot_svd_files,
    find_rotary_encoder,
    find_timeline_mat,
)

EYE_CAMERA_PRIORITY: tuple[str, ...] = ("eyeCamRight", "eyeCamLeft")
WHISKING_FALLBACK_CAMERA = "frontCam"
WHISKING_SIGN_CORRELATION_THRESHOLD = -0.3


def _sampling_rate_from_timestamps(timestamps: np.ndarray) -> float:
    """Estimate sampling rate from monotonically increasing timestamps."""
    if len(timestamps) < 2:
        raise ValueError("Need at least two timestamps to estimate sampling rate.")
    return float(1.0 / np.median(np.diff(timestamps)))


def _interpolate_to_timestamps(
    source_timestamps: np.ndarray,
    source_values: np.ndarray,
    target_timestamps: np.ndarray,
) -> np.ndarray:
    """Interpolate one-dimensional values to target timestamps."""
    return np.interp(target_timestamps, source_timestamps, source_values)


def _extract_whisking_amplitude(motion_svd: np.ndarray) -> np.ndarray:
    """Extract unnormalised whisking amplitude from motion SVD."""
    if motion_svd.ndim == 2:
        motion_data = motion_svd[:, 0].copy()
    else:
        motion_data = motion_svd.copy()

    bins = np.arange(-1, 1, 0.02)
    hist, _ = np.histogram(motion_data, bins=bins)
    rest_point = bins[np.argmax(hist)]
    return np.abs(motion_data - rest_point)


def _slow_correlation(
    first: np.ndarray, second: np.ndarray, sampling_rate: float
) -> float:
    """Compute low-frequency correlation between two traces."""
    valid_mask = ~(np.isnan(first) | np.isnan(second))
    if np.sum(valid_mask) < 10:
        return float("nan")

    try:
        sos = scipy_signal.butter(
            3,
            0.01,
            btype="lowpass",
            fs=sampling_rate,
            output="sos",
        )
        slow_first = scipy_signal.sosfiltfilt(sos, first[valid_mask])
        slow_second = scipy_signal.sosfiltfilt(sos, second[valid_mask])
    except ValueError:
        return float("nan")

    return float(np.corrcoef(slow_first, slow_second)[0, 1])


def _verify_whisking_sign(
    whisking: np.ndarray,
    wheel_velocity: np.ndarray | None,
    sampling_rate: float,
) -> np.ndarray:
    """Flip whisking sign if slow wheel-whisking correlation is strongly negative."""
    if wheel_velocity is None:
        return whisking

    correlation = _slow_correlation(whisking, wheel_velocity, sampling_rate)
    if np.isfinite(correlation) and correlation < WHISKING_SIGN_CORRELATION_THRESHOLD:
        return -whisking

    return whisking


def _normalize_whisking(whisking: np.ndarray) -> np.ndarray:
    """Normalise whisking to the [0, 1] range using robust percentiles."""
    lower = np.nanpercentile(whisking, 1)
    upper = np.nanpercentile(whisking, 100)
    if not np.isfinite(lower) or not np.isfinite(upper) or upper == lower:
        return np.zeros_like(whisking)

    whisking_norm = (whisking - lower) / (upper - lower)
    return np.clip(whisking_norm, 0, 1)


def _camera_keys(camera_file_path: Path) -> set[str]:
    """Return available keys in one motSVD file."""
    with np.load(camera_file_path, allow_pickle=True) as npz:
        return set(npz.files)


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


def convert_physio_recording(
    locator: RecordingLocator,
    animal: str,
    date: str,
    experiment_id: int,
    bids_stem: str,
    bids_root: Path,
    console: Optional[Any] = None,
) -> None:
    """Convert physiology data for one recording to BIDS physio files.

    Parameters
    ----------
    locator : RecordingLocator
        Locator used to resolve source data paths.
    animal : str
        Animal identifier.
    date : str
        Recording date in `YYYY-MM-DD` format.
    experiment_id : int
        Experiment identifier.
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

    session_entity = next(
        (part for part in bids_stem.split("_") if part.startswith("ses-")),
        None,
    )
    if session_entity is None:
        out_dir = bids_root / f"sub-{animal}" / "fusi"
    else:
        out_dir = bids_root / f"sub-{animal}" / session_entity / "fusi"
    output_stem = bids_stem

    try:
        timeline_path = find_timeline_mat(locator, animal, date, experiment_id)
    except FileNotFoundError as e:
        log("error", f"physio {output_stem}: {e}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    wheel_timestamps: Optional[np.ndarray] = None
    wheel_velocity: Optional[np.ndarray] = None
    wheel_out = out_dir / f"{output_stem}_recording-wheel_physio"
    wheel_already_exists = (
        wheel_out.with_suffix(".tsv.gz").exists()
        and wheel_out.with_suffix(".json").exists()
    )
    try:
        encoder_path = find_rotary_encoder(locator, animal, date, experiment_id)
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
        log("skip", f"{output_stem} wheel: rotary encoder not found")

    try:
        mot_svd_paths = find_mot_svd_files(locator, animal, date, experiment_id)
    except FileNotFoundError:
        log("skip", f"{output_stem} eye/whisking: motSVD not found")
        return

    camera_keys = {
        camera_name: _camera_keys(camera_path)
        for camera_name, camera_path in mot_svd_paths.items()
    }

    eye_out = out_dir / f"{output_stem}_recording-eye_physio"
    if (
        eye_out.with_suffix(".tsv.gz").exists()
        and eye_out.with_suffix(".json").exists()
    ):
        log("skip", f"{eye_out.name}.{{tsv.gz,json}}")
    else:
        eye_timestamps: Optional[np.ndarray] = None
        eye_data_columns = []
        eye_column_names: list[str] = []
        eye_column_metadata: dict[str, dict] = {}

        eye_position_camera = next(
            (
                camera_name
                for camera_name in EYE_CAMERA_PRIORITY
                if camera_name in camera_keys
                and "pupil_pos" in camera_keys[camera_name]
            ),
            None,
        )

        if eye_position_camera is not None:
            try:
                eye_pos_df = load_eye_position(
                    camera_file_path=mot_svd_paths[eye_position_camera],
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
                    "SourceCamera": eye_position_camera,
                }
            except ValueError as e:
                log("warn", f"{output_stem} eye position ({eye_position_camera}): {e}")

        pupil_camera_candidates = [
            camera_name
            for camera_name in EYE_CAMERA_PRIORITY
            if camera_name in camera_keys and "pupil_size" in camera_keys[camera_name]
        ]
        if not pupil_camera_candidates:
            pupil_camera_candidates = [
                camera_name
                for camera_name, keys in camera_keys.items()
                if "pupil_size" in keys
            ]

        pupil_values = []
        pupil_used_cameras: list[str] = []
        for camera_name in pupil_camera_candidates:
            try:
                pupil_df = load_pupil_size(
                    camera_file_path=mot_svd_paths[camera_name],
                    timeline_path=timeline_path,
                    normalize_by_median=True,
                )
            except ValueError as e:
                log("warn", f"{output_stem} pupil ({camera_name}): {e}")
                continue

            pupil_timestamps = pupil_df.index.to_numpy(dtype=float)
            pupil_trace = pupil_df["pupil_size"].to_numpy()

            if eye_timestamps is None:
                eye_timestamps = pupil_timestamps
                pupil_values.append(pupil_trace)
            else:
                pupil_values.append(
                    _interpolate_to_timestamps(
                        source_timestamps=pupil_timestamps,
                        source_values=pupil_trace,
                        target_timestamps=eye_timestamps,
                    )
                )

            pupil_used_cameras.append(camera_name)

        if pupil_values and eye_timestamps is not None:
            combined_pupil = np.nanmean(np.column_stack(pupil_values), axis=1)
            eye_data_columns.append(combined_pupil)
            eye_column_names.append("pupil_size")
            eye_column_metadata["pupil_size"] = {
                "Description": "Pupil area normalised by the recording median.",
                "Units": "a.u.",
                "SourceCameras": pupil_used_cameras,
                "CombinationMethod": "mean"
                if len(pupil_used_cameras) > 1
                else "single_camera",
            }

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
        else:
            log("skip", f"{output_stem} eye: no usable pupil_pos or pupil_size traces")

    whisking_out = out_dir / f"{output_stem}_recording-whisking_physio"
    if (
        whisking_out.with_suffix(".tsv.gz").exists()
        and whisking_out.with_suffix(".json").exists()
    ):
        log("skip", f"{whisking_out.name}.{{tsv.gz,json}}")
    else:
        whisking_cameras = [
            camera_name
            for camera_name in EYE_CAMERA_PRIORITY
            if camera_name in camera_keys and "motion_tc" in camera_keys[camera_name]
        ]
        if not whisking_cameras and (
            WHISKING_FALLBACK_CAMERA in camera_keys
            and "motion_tc" in camera_keys[WHISKING_FALLBACK_CAMERA]
        ):
            whisking_cameras = [WHISKING_FALLBACK_CAMERA]

        if not whisking_cameras:
            log("skip", f"{output_stem} whisking: no motion_tc in eye cams or frontCam")
            return

        whisking_timestamps: np.ndarray | None = None
        whisking_components: list[np.ndarray] = []
        whisking_used_cameras: list[str] = []
        for camera_name in whisking_cameras:
            try:
                motion_df = load_motion_svd(
                    camera_file_path=mot_svd_paths[camera_name],
                    timeline_path=timeline_path,
                )
            except ValueError as e:
                log("warn", f"{output_stem} whisking ({camera_name}): {e}")
                continue

            motion_timestamps = motion_df.index.to_numpy(dtype=float)
            whisking_component = _extract_whisking_amplitude(motion_df.to_numpy())
            if whisking_timestamps is None:
                whisking_timestamps = motion_timestamps
            else:
                whisking_component = _interpolate_to_timestamps(
                    source_timestamps=motion_timestamps,
                    source_values=whisking_component,
                    target_timestamps=whisking_timestamps,
                )

            whisking_components.append(whisking_component)
            whisking_used_cameras.append(camera_name)

        if whisking_timestamps is None or not whisking_components:
            log("skip", f"{output_stem} whisking: no usable motion_tc traces")
            return

        try:
            whisking_sampling_rate = _sampling_rate_from_timestamps(whisking_timestamps)
        except ValueError:
            log("skip", f"{output_stem} whisking: insufficient timestamps")
            return

        combined_whisking = whisking_components[0]
        combination_method = "single_camera"
        between_camera_corr: float | None = None
        if len(whisking_components) >= 2:
            between_camera_corr = _slow_correlation(
                whisking_components[0],
                whisking_components[1],
                whisking_sampling_rate,
            )
            if np.isfinite(between_camera_corr) and between_camera_corr < 0:
                combined_whisking = 0.5 * (
                    whisking_components[0] - whisking_components[1]
                )
                combination_method = "difference"
            else:
                combined_whisking = 0.5 * (
                    whisking_components[0] + whisking_components[1]
                )
                combination_method = "mean"

        wheel_velocity_resampled: Optional[np.ndarray] = None
        if wheel_timestamps is not None and wheel_velocity is not None:
            wheel_velocity_resampled = _interpolate_to_timestamps(
                source_timestamps=wheel_timestamps,
                source_values=wheel_velocity,
                target_timestamps=whisking_timestamps,
            )

        combined_whisking = _verify_whisking_sign(
            whisking=combined_whisking,
            wheel_velocity=wheel_velocity_resampled,
            sampling_rate=whisking_sampling_rate,
        )
        whisking = _normalize_whisking(combined_whisking)

        whisking_metadata: dict[str, Any] = {
            "Description": "Whisking amplitude estimated from motion SVD and wheel velocity.",
            "Units": "a.u.",
            "SourceCameras": whisking_used_cameras,
            "PrimaryCamera": whisking_used_cameras[0],
            "CombinationMethod": combination_method,
        }
        if between_camera_corr is not None and np.isfinite(between_camera_corr):
            whisking_metadata["BetweenCameraSlowCorrelation"] = between_camera_corr

        save_physio_bids(
            data=whisking,
            timestamps=whisking_timestamps,
            columns=["whisking"],
            output_path=whisking_out,
            column_metadata={"whisking": whisking_metadata},
        )
        log("green", f"physio {whisking_out.name}.{{tsv.gz,json}}")
