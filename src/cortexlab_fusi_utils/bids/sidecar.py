"""BIDS sidecar JSON building utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .io import RecordingLocator, SequenceMetadata, find_timeline_mat


@dataclass
class HardwareConfig:
    """Hardware configuration for fUSI BIDS sidecar.

    These are parameters that can't be automatically determined from the data
    and need to be provided by the user.
    """

    manufacturer: str = "Verasonics"
    manufacturers_model_name: str = "Vantage 128"
    software_versions: str = "Custom MATLAB-based UI (Alan Urban Technology Consulting)"
    probe_manufacturer: str = "Vermon"
    probe_model: str = "L22-Xtech"
    probe_type: str = "linear"
    probe_number_of_elements: int = 128
    probe_focal_depth: float = 8.0
    probe_focal_width: float = 1.6


@dataclass
class TaskConfig:
    """Task configuration for fUSI BIDS sidecar."""

    task_name: str = "awake"
    task_description: str = "Resting-state fUSI recording"


DEFAULT_HARDWARE_CONFIG = HardwareConfig()
DEFAULT_TASK_CONFIG = TaskConfig()


def build_sequence_sidecar(
    meta: SequenceMetadata,
    hardware: Optional[HardwareConfig] = None,
) -> dict[str, Any]:
    """Build the sequence-parameter portion of a BIDS fUSI sidecar JSON.

    Parameters
    ----------
    meta : SequenceMetadata
        Sequence metadata loaded from the `_fus.mat` file.
    hardware : HardwareConfig, optional
        Hardware configuration. Uses defaults if not provided.

    Returns
    -------
    dict
        Sidecar fields describing the acquisition hardware and sequence.
    """
    hw = hardware or DEFAULT_HARDWARE_CONFIG
    autc = meta.autc_meta

    return {
        "Manufacturer": hw.manufacturer,
        "ManufacturersModelName": hw.manufacturers_model_name,
        "SoftwareVersions": hw.software_versions,
        "ProbeManufacturer": hw.probe_manufacturer,
        "ProbeModel": hw.probe_model,
        "ProbeType": hw.probe_type,
        "ProbeCentralFrequency": autc["transmit_frequency"],
        "ProbeNumberOfElements": hw.probe_number_of_elements,
        "ProbePitch": autc["probe_pitch"],
        "ProbeFocalDepth": hw.probe_focal_depth,
        "ProbeFocalWidth": hw.probe_focal_width,
        "UltrasoundTransmitFrequency": autc["transmit_frequency"],
        "UltrasoundPulseRepetitionFrequency": autc["pulse_repetition_frequency"],
        "PlaneWaveAngles": autc["plane_wave_angles"].tolist(),
        "CompoundSamplingFrequency": autc["compound_sampling_frequency"],
        "ProbeVoltage": meta.probe_voltage,
        "ClutterFilterWindowDuration": meta.clutter_filter_window_duration,
        "PowerDopplerIntegrationDuration": meta.power_doppler_integration_duration,
    }


def build_functional_sidecar(
    meta: SequenceMetadata,
    locator: RecordingLocator,
    animal: str,
    date: str,
    experiment_id: int,
    task: Optional[TaskConfig] = None,
    hardware: Optional[HardwareConfig] = None,
) -> dict[str, Any]:
    """Build the complete BIDS sidecar JSON for a functional fUSI scan.

    Parameters
    ----------
    meta : SequenceMetadata
        Sequence metadata loaded from the `_fus.mat` file.
    locator : RecordingLocator
        Locator used to resolve source data paths.
    animal : str
        Animal identifier.
    date : str
        Recording date in `YYYY-MM-DD` format.
    experiment_id : int
        Experiment identifier.
    task : TaskConfig, optional
        Task configuration. Uses defaults if not provided.
    hardware : HardwareConfig, optional
        Hardware configuration. Uses defaults if not provided.

    Returns
    -------
    dict
        Complete sidecar JSON content for the functional scan.
    """
    from cortexlab_fusi_utils.io import load_iq_block_times

    tk = task or DEFAULT_TASK_CONFIG
    timeline_path = find_timeline_mat(locator, animal, date, experiment_id)
    block_times = load_iq_block_times(timeline_path)

    n_complete_blocks = (
        len(block_times) // meta.iq_blocks_per_doppler_frame
    ) * meta.iq_blocks_per_doppler_frame
    doppler_times = block_times[: n_complete_blocks : meta.iq_blocks_per_doppler_frame]

    sidecar = build_sequence_sidecar(meta, hardware)
    sidecar.update(
        {
            "TaskName": tk.task_name,
            "TaskDescription": tk.task_description,
            "FrameAcquisitionDuration": meta.power_doppler_integration_duration,
            "VolumeTiming": doppler_times.tolist(),
        }
    )
    return sidecar


def build_scans_tsv(
    functional_df: pd.DataFrame,
    angio_df: pd.DataFrame,
    animal: str,
) -> pd.DataFrame:
    """Build a `*_scans.tsv` DataFrame for a single subject.

    Parameters
    ----------
    functional_df : pandas.DataFrame
        Table describing functional BIDS outputs.
    angio_df : pandas.DataFrame
        Table describing angiography BIDS outputs.
    animal : str
        Animal identifier used to filter both tables.

    Returns
    -------
    pandas.DataFrame
        Rows for the subject's `*_scans.tsv` file.
    """
    rows = []

    func_rows = functional_df[functional_df["animal"] == animal]
    for _, row in func_rows.iterrows():
        rel = str(row["bids_path"]).split("/", 1)[1]
        rows.append(
            {
                "filename": rel,
                "acq_time": row["acq_time"],
                "experiment_id": int(row["experiment_id"]),
            }
        )

    angio_rows = angio_df[angio_df["animal"] == animal]
    for _, row in angio_rows.iterrows():
        rel = str(row["bids_path"]).split("/", 1)[1]
        rows.append(
            {"filename": rel, "acq_time": row["acq_time"], "experiment_id": "n/a"}
        )

    return pd.DataFrame(rows, columns=["filename", "acq_time", "experiment_id"])


def find_bids_paths(
    animal: str,
    bids_root: Path,
    date: Optional[str] = None,
    experiment_id: Optional[int] = None,
) -> list[Path]:
    """Return absolute BIDS paths for a subject, optionally filtered.

    Parameters
    ----------
    animal : str
        Animal identifier.
    bids_root : pathlib.Path
        Root of the BIDS dataset.
    date : str, optional
        Restrict matches to acquisitions whose `acq_time` starts with this date.
    experiment_id : int, optional
        Restrict matches to a single experiment identifier.

    Returns
    -------
    list[pathlib.Path]
        Absolute paths listed in the subject scans table after filtering.
    """
    scans_tsv = bids_root / f"sub-{animal}" / f"sub-{animal}_scans.tsv"
    if not scans_tsv.is_file():
        raise FileNotFoundError(f"Scans TSV not found: {scans_tsv}")

    df = pd.read_csv(scans_tsv, sep="\t")

    if date is not None:
        df = df[df["acq_time"].str.startswith(date)]
    if experiment_id is not None:
        df = df[df["experiment_id"] == experiment_id]

    return [bids_root / f"sub-{animal}" / fn for fn in df["filename"]]
