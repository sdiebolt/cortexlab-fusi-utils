"""File finding and fUSI data loading utilities for BIDS conversion."""

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

from cortexlab_fusi_utils.io import (
    AUTCMetadata,
    load_autc_metadata,
    load_iq_block_times,
)


@dataclass
class VoxelDimensions:
    """Voxel dimensions in millimeters."""

    x: float
    y: float
    z: float


@dataclass
class SpatialInfo:
    """Spatial information computed from AUTCMetadata."""

    voxel_dims: VoxelDimensions
    lateral_coords: np.ndarray
    axial_coords: np.ndarray


def compute_spatial_info(autc_meta: AUTCMetadata) -> SpatialInfo:
    """Compute voxel dimensions and spatial coordinates from AUTCMetadata.

    Parameters
    ----------
    autc_meta : AUTCMetadata
        Metadata from the AUTC MAT file.

    Returns
    -------
    SpatialInfo
        Computed spatial information.
    """
    lateral = autc_meta["lateral_coords"]
    axial = autc_meta["axial_coords"]

    dx = np.median(np.diff(lateral)) if len(lateral) > 1 else 0.1
    dy = np.median(np.diff(axial)) if len(axial) > 1 else 0.1
    # Slice width is hardcoded as 400 um since we always assume the probe used is the
    # L22-14vX from Verasonics.
    dz = 0.4

    return SpatialInfo(
        voxel_dims=VoxelDimensions(x=dx, y=dy, z=dz),
        lateral_coords=lateral,
        axial_coords=axial,
    )


DEFAULT_CAMERA_NAMES: tuple[str, ...] = (
    "eyeCamRight",
    "eyeCamLeft",
    "frontCam",
    "bellyCam",
)


@dataclass
class RecordingLocator:
    """Locates raw source files for a recording using standard cortexlab conventions.

    Assumes the standard cortexlab directory layout,
    `{root}/{animal}/{date}/{experiment_id}/`, and standard cortexlab filenames
    (e.g. `{date}_{experiment_id}_{animal}_fus.mat`). `root` is `server_root`
    unless the animal has an entry in `animal_roots` (e.g. when animals are split
    across multiple servers).

    Attributes
    ----------
    server_root : pathlib.Path
        Default root directory containing per-animal source data.
    animal_roots : dict[str, pathlib.Path]
        Per-animal root directory overrides, for animals whose data does not live
        under `server_root / animal`.
    camera_names : tuple[str, ...]
        Ordered camera names used to search for motion SVD files.
    preprocessed_npz_filename : str
        Format string for the preprocessed fUSI NPZ filename. Variables: `date` and
        `experiment_id`.
    """

    server_root: Path
    animal_roots: dict[str, Path] = field(default_factory=dict)
    camera_names: tuple[str, ...] = DEFAULT_CAMERA_NAMES
    preprocessed_npz_filename: str = "fUSi_preprocessed_{date}_{experiment_id}_50.npz"

    def animal_root(self, animal: str) -> Path:
        """Return the root data directory for an animal.

        Parameters
        ----------
        animal : str
            Animal identifier.

        Returns
        -------
        pathlib.Path
            Root directory containing the animal's source data.
        """
        return self.animal_roots.get(animal, self.server_root / animal)

    def session_dir(self, animal: str, date: str, experiment_id: int) -> Path:
        """Return the source directory for one recording.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        experiment_id : int
            Experiment identifier.

        Returns
        -------
        pathlib.Path
            Directory containing the recording's raw source files.
        """
        return self.animal_root(animal) / date / str(experiment_id)

    def fus_mat(self, animal: str, date: str, experiment_id: int) -> Path:
        """Return the expected path to the raw `_fus.mat` file.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        experiment_id : int
            Experiment identifier.

        Returns
        -------
        pathlib.Path
            Expected `_fus.mat` path for the recording.
        """
        return (
            self.session_dir(animal, date, experiment_id)
            / f"{date}_{experiment_id}_{animal}_fus.mat"
        )

    def timeline_mat(self, animal: str, date: str, experiment_id: int) -> Path:
        """Return the expected path to the raw `Timeline.mat` file.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        experiment_id : int
            Experiment identifier.

        Returns
        -------
        pathlib.Path
            Expected `Timeline.mat` path for the recording.
        """
        return (
            self.session_dir(animal, date, experiment_id)
            / f"{date}_{experiment_id}_{animal}_Timeline.mat"
        )

    def mot_svd_for_camera(
        self, animal: str, date: str, experiment_id: int, camera_name: str
    ) -> Path:
        """Return the expected motion-SVD NPZ path for one camera and recording.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        experiment_id : int
            Experiment identifier.
        camera_name : str
            Camera name used in the motSVD filename.

        Returns
        -------
        pathlib.Path
            Expected motSVD archive path for the recording.
        """
        return (
            self.session_dir(animal, date, experiment_id)
            / f"{date}_{experiment_id}_{animal}_{camera_name}_motSVD.npz"
        )

    def available_mot_svds(
        self,
        animal: str,
        date: str,
        experiment_id: int,
        camera_names: tuple[str, ...] | None = None,
    ) -> dict[str, Path]:
        """Return available motion-SVD files for one recording.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        experiment_id : int
            Experiment identifier.
        camera_names : tuple[str, ...], optional
            Camera names to search, in priority order. If None, uses
            `self.camera_names`.

        Returns
        -------
        dict[str, pathlib.Path]
            Mapping from camera name to existing motSVD path.
        """
        cameras = self.camera_names if camera_names is None else camera_names
        mot_svd_paths: dict[str, Path] = {}
        for camera_name in cameras:
            candidate = self.mot_svd_for_camera(
                animal, date, experiment_id, camera_name
            )
            if candidate.is_file():
                mot_svd_paths[camera_name] = candidate
        return mot_svd_paths

    def rotary_encoder(self, animal: str, date: str, experiment_id: int) -> Path:
        """Return the expected path to the rotary encoder recording.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        experiment_id : int
            Experiment identifier.

        Returns
        -------
        pathlib.Path
            Expected rotary encoder path for the recording.
        """
        return self.session_dir(animal, date, experiment_id) / "rotaryEncoder.raw.npy"

    def fusi_npz(self, animal: str, date: str, experiment_id: int) -> Path:
        """Return the expected path to the preprocessed fUSI archive.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        experiment_id : int
            Experiment identifier.

        Returns
        -------
        pathlib.Path
            Expected preprocessed fUSI archive path for the recording.
        """
        return self.session_dir(
            animal, date, experiment_id
        ) / self.preprocessed_npz_filename.format(
            date=date, experiment_id=experiment_id
        )

    def reference_scan(self, animal: str) -> Path:
        """Return the latest angiography reference scan for an animal.

        Parameters
        ----------
        animal : str
            Animal identifier.

        Returns
        -------
        pathlib.Path
            Path to the latest matching reference scan archive.
        """
        animal_path = self.animal_root(animal)
        candidates = sorted(animal_path.glob("ReferenceScan_v*.npz"))
        if not candidates:
            raise FileNotFoundError(
                f"No reference scan found for {animal} in {animal_path}"
            )
        return candidates[-1]


def find_fus_mat(
    locator: RecordingLocator, animal: str, date: str, experiment_id: int
) -> Path:
    """Return the path to the `_fus.mat` file for a recording.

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

    Returns
    -------
    pathlib.Path
        Path to the matching `_fus.mat` file.
    """
    fus_mat_path = locator.fus_mat(animal, date, experiment_id)
    if not fus_mat_path.is_file():
        raise FileNotFoundError(f"_fus.mat not found: {fus_mat_path}")
    return fus_mat_path


def find_timeline_mat(
    locator: RecordingLocator, animal: str, date: str, experiment_id: int
) -> Path:
    """Return the path to the `Timeline.mat` file for a recording.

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

    Returns
    -------
    pathlib.Path
        Path to the matching `Timeline.mat` file.
    """
    timeline_path = locator.timeline_mat(animal, date, experiment_id)
    if not timeline_path.is_file():
        raise FileNotFoundError(f"Timeline.mat not found: {timeline_path}")
    return timeline_path


def find_mot_svd_files(
    locator: RecordingLocator,
    animal: str,
    date: str,
    experiment_id: int,
    camera_names: tuple[str, ...] | None = None,
) -> dict[str, Path]:
    """Return available Facemap motSVD NPZ files for a recording.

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
    camera_names : tuple[str, ...], optional
        Camera names to search, in priority order. If None, uses locator defaults.

    Returns
    -------
    dict[str, pathlib.Path]
        Mapping from camera name to existing motSVD path.

    Raises
    ------
    FileNotFoundError
        If no motSVD files are found for the requested recording.
    """
    searched_cameras = locator.camera_names if camera_names is None else camera_names
    mot_svd_paths = locator.available_mot_svds(
        animal=animal,
        date=date,
        experiment_id=experiment_id,
        camera_names=camera_names,
    )
    if not mot_svd_paths:
        searched = ", ".join(searched_cameras)
        raise FileNotFoundError(
            "motSVD files not found for "
            f"{animal} {date} experiment_id {experiment_id}. "
            f"Searched cameras: {searched}"
        )
    return mot_svd_paths


def find_rotary_encoder(
    locator: RecordingLocator, animal: str, date: str, experiment_id: int
) -> Path:
    """Return the path to the rotary encoder file for a recording.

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

    Returns
    -------
    pathlib.Path
        Path to the matching rotary encoder file.
    """
    encoder_path = locator.rotary_encoder(animal, date, experiment_id)
    if not encoder_path.is_file():
        raise FileNotFoundError(f"Rotary encoder file not found: {encoder_path}")
    return encoder_path


def compute_tr(
    locator: RecordingLocator,
    animal: str,
    date: str,
    experiment_id: int,
    iq_blocks_per_doppler_frame: int,
) -> float:
    """Compute TR from complete Doppler-frame onset times.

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
    iq_blocks_per_doppler_frame : int
        Number of IQ blocks integrated into each Doppler frame.

    Returns
    -------
    float
        Median interval between Doppler-frame onset times in seconds.

    Raises
    ------
    ValueError
        If fewer than two complete Doppler frames are available.
    """
    timeline_path = find_timeline_mat(locator, animal, date, experiment_id)
    block_times = load_iq_block_times(timeline_path)
    n_complete_blocks = (
        len(block_times) // iq_blocks_per_doppler_frame
    ) * iq_blocks_per_doppler_frame
    doppler_times = block_times[:n_complete_blocks:iq_blocks_per_doppler_frame]
    if len(doppler_times) < 2:
        raise ValueError(
            "Need at least two complete Doppler frames to compute TR from Timeline "
            "block times."
        )
    return float(np.median(np.diff(doppler_times)))


class SequenceMetadata:
    """Metadata extracted from a `_fus.mat` file plus computed values.

    Parameters
    ----------
    autc_meta : AUTCMetadata
        Raw metadata from load_autc_metadata.
    spatial : SpatialInfo
        Computed spatial information, including voxel dimensions.
    tr : float
        Repetition time in seconds.
    probe_voltage : float
        Probe HV voltage in volts.
    n_iq_frames_per_hardware_block : int
        Number of IQ frames per hardware block.
    svd_hp_threshold : float
        SVD high-pass filter threshold.
    low_rank_kernel : float
        Low-rank kernel filter parameter.
    iq_blocks_per_doppler_frame : int
        Number of IQ blocks integrated into one Doppler frame.
    doppler_frames_per_clutter_window : int
        Number of Doppler frames used by the clutter filter.

    Attributes
    ----------
    autc_meta : AUTCMetadata
        Raw metadata from load_autc_metadata.
    spatial : SpatialInfo
        Computed spatial information (voxel dimensions).
    probe_voltage : float
        Probe HV voltage in volts.
    n_iq_frames_per_hardware_block : int
        Number of IQ frames per hardware block.
    svd_hp_threshold : float
        SVD high-pass filter threshold.
    low_rank_kernel : float
        Low-rank kernel filter parameter.
    tr : float
        Repetition time in seconds (median inter-block interval).
    power_doppler_integration_duration : float
        Duration of one power Doppler frame.
    clutter_filter_window_duration : float
        Duration of the SVD clutter filter window.
    """

    def __init__(
        self,
        autc_meta: AUTCMetadata,
        spatial: SpatialInfo,
        tr: float,
        probe_voltage: float,
        n_iq_frames_per_hardware_block: int,
        svd_hp_threshold: float,
        low_rank_kernel: float,
        iq_blocks_per_doppler_frame: int,
        doppler_frames_per_clutter_window: int,
    ) -> None:
        """Initialise sequence metadata and derived timing values.

        Parameters
        ----------
        autc_meta : AUTCMetadata
            Raw AUTC metadata loaded from the sequence file.
        spatial : SpatialInfo
            Derived spatial metadata, including voxel dimensions.
        tr : float
            Repetition time in seconds.
        probe_voltage : float
            Probe high-voltage setting in volts.
        n_iq_frames_per_hardware_block : int
            Number of IQ frames stored in each hardware block.
        svd_hp_threshold : float
            High-pass threshold used by the SVD clutter filter.
        low_rank_kernel : float
            Low-rank kernel parameter from the acquisition settings.
        iq_blocks_per_doppler_frame : int
            Number of IQ blocks integrated into each Doppler frame.
        doppler_frames_per_clutter_window : int
            Number of Doppler frames contributing to each clutter window.
        """
        self.autc_meta = autc_meta
        self.spatial = spatial
        self.tr = tr
        self.probe_voltage = probe_voltage
        self.n_iq_frames_per_hardware_block = n_iq_frames_per_hardware_block
        self.svd_hp_threshold = svd_hp_threshold
        self.low_rank_kernel = low_rank_kernel
        self.iq_blocks_per_doppler_frame = iq_blocks_per_doppler_frame
        self.doppler_frames_per_clutter_window = doppler_frames_per_clutter_window
        fs = autc_meta["compound_sampling_frequency"]
        n_iq_per_doppler = n_iq_frames_per_hardware_block * iq_blocks_per_doppler_frame
        self.power_doppler_integration_duration: float = n_iq_per_doppler / fs
        n_iq_clutter = n_iq_per_doppler * doppler_frames_per_clutter_window
        self.clutter_filter_window_duration: float = n_iq_clutter / fs


def load_sequence_metadata(
    locator: RecordingLocator,
    animal: str,
    date: str,
    experiment_id: int,
    iq_blocks_per_doppler_frame: int,
    doppler_frames_per_clutter_window: int,
) -> SequenceMetadata:
    """Load sequence acquisition metadata from the `_fus.mat` HDF5 file.

    Computes TR from block times and voxel dimensions from AUTCMetadata.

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
    iq_blocks_per_doppler_frame : int
        Number of IQ blocks integrated into each Doppler frame (from preprocessing).
    doppler_frames_per_clutter_window : int
        Number of Doppler frames contributing to each clutter filter window.

    Returns
    -------
    SequenceMetadata
        Metadata extracted from the raw sequence file and derived timing values.
    """
    fus_mat_path = find_fus_mat(locator, animal, date, experiment_id)
    autc_meta = load_autc_metadata(fus_mat_path)
    spatial = compute_spatial_info(autc_meta)
    tr = compute_tr(locator, animal, date, experiment_id, iq_blocks_per_doppler_frame)

    with h5py.File(fus_mat_path, "r") as f:
        par_seq = f["doppler"]["params"]["parSeq"]
        probe_voltage = float(np.array(par_seq["HVset"]).item())
        n_iq_frames_per_block = int(np.array(par_seq["HQ"]["NfrBk"]).item())
        svd_hp_threshold = float(np.array(par_seq["filterHP"]).item())
        low_rank_kernel = float(np.array(par_seq["filterLRK"]).item())

    return SequenceMetadata(
        autc_meta=autc_meta,
        spatial=spatial,
        tr=tr,
        probe_voltage=probe_voltage,
        n_iq_frames_per_hardware_block=n_iq_frames_per_block,
        svd_hp_threshold=svd_hp_threshold,
        low_rank_kernel=low_rank_kernel,
        iq_blocks_per_doppler_frame=iq_blocks_per_doppler_frame,
        doppler_frames_per_clutter_window=doppler_frames_per_clutter_window,
    )


def load_fusi_as_nifti(
    locator: RecordingLocator,
    animal: str,
    date: str,
    experiment_id: int,
    iq_blocks_per_doppler_frame: int,
    doppler_frames_per_clutter_window: int,
) -> nib.Nifti1Image:
    """Load a preprocessed fUSI file and return a NIfTI image.

    Parameters
    ----------
    locator : RecordingLocator
        Locator used to resolve source data paths.
    animal : str
        Animal identifier.
    date : str
        Recording date in YYYY-MM-DD format.
    experiment_id : int
        Experiment identifier.
    iq_blocks_per_doppler_frame : int
        Number of IQ blocks integrated into each Doppler frame (from preprocessing).
    doppler_frames_per_clutter_window : int
        Number of Doppler frames contributing to each clutter filter window.

    Returns
    -------
    nib.Nifti1Image
        4D NIfTI image with correct affine and header.
    """
    fusi_path = locator.fusi_npz(animal, date, experiment_id)
    if not fusi_path.is_file():
        raise FileNotFoundError(f"fUSI file not found: {fusi_path}")

    meta = load_sequence_metadata(
        locator,
        animal,
        date,
        experiment_id,
        iq_blocks_per_doppler_frame,
        doppler_frames_per_clutter_window,
    )
    vx = meta.spatial.voxel_dims
    tr = meta.tr

    data = np.load(fusi_path, allow_pickle=True)
    power_doppler = data["power_doppler"].transpose(2, 1, 0)[:, :, np.newaxis, :]

    affine = np.diag([vx.x, vx.y, vx.z, 1.0])
    img = nib.Nifti1Image(power_doppler, affine)

    header = img.header
    header.set_zooms([vx.x, vx.y, vx.z, tr])
    header.set_xyzt_units("mm", "sec")
    header["qform_code"] = 1
    header["sform_code"] = 0

    return img


def load_angio_as_nifti(
    locator: RecordingLocator,
    animal: str,
    iq_blocks_per_doppler_frame: int,
    doppler_frames_per_clutter_window: int,
) -> nib.Nifti1Image:
    """Load the latest reference (angiography) scan and return as a NIfTI image.

    Uses voxel dimensions from the first available functional scan of the animal.

    Parameters
    ----------
    locator : RecordingLocator
        Locator used to resolve source data paths.
    animal : str
        Animal identifier.
    iq_blocks_per_doppler_frame : int
        Number of IQ blocks integrated into each Doppler frame (from preprocessing).
    doppler_frames_per_clutter_window : int
        Number of Doppler frames contributing to each clutter filter window.

    Returns
    -------
    nib.Nifti1Image
        Angiography volume with an affine built from the best available voxel sizes.
    """
    source_path = locator.reference_scan(animal)
    data = np.load(source_path, allow_pickle=True)

    candidates = sorted(
        locator.animal_root(animal).glob("*/**/fUSi_preprocessed_*.npz")
    )
    if candidates:
        first_fusi = candidates[0]
        parts = first_fusi.parent.name.split("_")
        if len(parts) >= 2:
            date = first_fusi.parent.parent.name
            experiment_id = int(parts[-1])
            try:
                meta = load_sequence_metadata(
                    locator,
                    animal,
                    date,
                    experiment_id,
                    iq_blocks_per_doppler_frame,
                    doppler_frames_per_clutter_window,
                )
                vx = meta.spatial.voxel_dims
            except (FileNotFoundError, OSError):
                vx = VoxelDimensions(x=0.0907, y=0.0488, z=0.4)
        else:
            vx = VoxelDimensions(x=0.0907, y=0.0488, z=0.4)
    else:
        vx = VoxelDimensions(x=0.0907, y=0.0488, z=0.4)

    anat = data["anat"].transpose(1, 0, 2)

    affine = np.diag([vx.x, vx.y, vx.z, 1.0])
    img = nib.Nifti1Image(anat, affine)

    header = img.header
    header.set_zooms([vx.x, vx.y, vx.z])
    header.set_xyzt_units("mm")
    header["qform_code"] = 1
    header["sform_code"] = 0

    return img
