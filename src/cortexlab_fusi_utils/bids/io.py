"""File finding and fUSI data loading utilities for BIDS conversion."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import h5py
import nibabel as nib
import numpy as np

from cortexlab_fusi_utils.io import (
    AUTCMetadata,
    load_autc_metadata,
    load_iq_block_times,
)

IQ_BLOCKS_PER_DOPPLER_FRAME = 3
DOPPLER_FRAMES_PER_CLUTTER_WINDOW = 2

DEFAULT_EYE_CAM_NAME = "eyeCamRight"


def _default_animal_data_path(animal: str) -> Path:
    raise NotImplementedError(
        "No animal data path function configured. "
        "Use DataPathResolver to set a custom path function."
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
    dz = 0.4

    return SpatialInfo(
        voxel_dims=VoxelDimensions(x=dx, y=dy, z=dz),
        lateral_coords=lateral,
        axial_coords=axial,
    )


def compute_tr(animal: str, date: str, session: int) -> float:
    """Compute TR (repetition time) from block times.

    The TR is computed as the median inter-block interval, which corresponds
    to the time between consecutive IQ acquisition blocks.

    Parameters
    ----------
    animal : str
        Animal identifier.
    date : str
        Recording date in YYYY-MM-DD format.
    session : int
        Session number.

    Returns
    -------
    float
        TR in seconds.
    """
    timeline_path = find_timeline_mat(animal, date, session)
    block_times = load_iq_block_times(timeline_path)
    return float(np.median(np.diff(block_times)))


class DataPathResolver:
    """Resolves data paths for a given animal.

    Parameters
    ----------
    animal_data_path_func : callable, optional
        Function that takes an animal ID and returns its data root Path.
        Must be provided - no default is implemented.
    eye_cam_name : str
        Name of the eye camera used for motion SVD files.
    fusi_filename_pattern : str
        Format string for fUSI NPZ filenames. Variables: {date}, {session}, {animal}.
    fus_filename_pattern : str
        Format string for _fus.mat filenames. Variables: {date}, {session}, {animal}.
    timeline_filename_pattern : str
        Format string for Timeline.mat filenames. Variables: {date}, {session}, {animal}.
    iq_blocks_per_doppler_frame : int
        Number of IQ blocks per Doppler frame (from preprocessing).
    doppler_frames_per_clutter_window : int
        Number of Doppler frames per clutter filter window.
    """

    def __init__(
        self,
        animal_data_path_func: Optional[Callable[[str], Path]] = None,
        eye_cam_name: str = DEFAULT_EYE_CAM_NAME,
        fusi_filename_pattern: str = "fUSi_preprocessed_{date}_{session}_50.npz",
        fus_filename_pattern: str = "{date}_{session}_{animal}_fus.mat",
        timeline_filename_pattern: str = "{date}_{session}_{animal}_Timeline.mat",
        iq_blocks_per_doppler_frame: int = IQ_BLOCKS_PER_DOPPLER_FRAME,
        doppler_frames_per_clutter_window: int = DOPPLER_FRAMES_PER_CLUTTER_WINDOW,
    ):
        if animal_data_path_func is None:
            animal_data_path_func = _default_animal_data_path
        self._animal_data_path = animal_data_path_func
        self._eye_cam_name = eye_cam_name
        self._fusi_pattern = fusi_filename_pattern
        self._fus_pattern = fus_filename_pattern
        self._timeline_pattern = timeline_filename_pattern
        self.iq_blocks_per_doppler_frame = iq_blocks_per_doppler_frame
        self.doppler_frames_per_clutter_window = doppler_frames_per_clutter_window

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
        return self._animal_data_path(animal)

    def fus_mat(self, animal: str, date: str, session: int) -> Path:
        """Return the expected path to the raw `_fus.mat` file.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        session : int
            Session number.

        Returns
        -------
        pathlib.Path
            Expected `_fus.mat` path for the session.
        """
        return (
            self._animal_data_path(animal)
            / date
            / str(session)
            / self._fus_pattern.format(date=date, session=session, animal=animal)
        )

    def timeline_mat(self, animal: str, date: str, session: int) -> Path:
        """Return the expected path to the raw `Timeline.mat` file.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        session : int
            Session number.

        Returns
        -------
        pathlib.Path
            Expected `Timeline.mat` path for the session.
        """
        return (
            self._animal_data_path(animal)
            / date
            / str(session)
            / self._timeline_pattern.format(date=date, session=session, animal=animal)
        )

    def mot_svd(self, animal: str, date: str, session: int) -> Path:
        """Return the expected path to the Facemap motSVD archive.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        session : int
            Session number.

        Returns
        -------
        pathlib.Path
            Expected motSVD archive path for the session.
        """
        return (
            self._animal_data_path(animal)
            / date
            / str(session)
            / f"{date}_{session}_{animal}_{self._eye_cam_name}_motSVD.npz"
        )

    def rotary_encoder(self, animal: str, date: str, session: int) -> Path:
        """Return the expected path to the rotary encoder recording.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        session : int
            Session number.

        Returns
        -------
        pathlib.Path
            Expected rotary encoder path for the session.
        """
        return (
            self._animal_data_path(animal)
            / date
            / str(session)
            / "rotaryEncoder.raw.npy"
        )

    def fusi_npz(self, animal: str, date: str, session: int) -> Path:
        """Return the expected path to the preprocessed fUSI archive.

        Parameters
        ----------
        animal : str
            Animal identifier.
        date : str
            Recording date in `YYYY-MM-DD` format.
        session : int
            Session number.

        Returns
        -------
        pathlib.Path
            Expected preprocessed fUSI archive path for the session.
        """
        return (
            self._animal_data_path(animal)
            / date
            / str(session)
            / self._fusi_pattern.format(date=date, session=session, animal=animal)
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
        animal_path = self._animal_data_path(animal)
        candidates = sorted(animal_path.glob("ReferenceScan_v*.npz"))
        if not candidates:
            raise FileNotFoundError(
                f"No reference scan found for {animal} in {animal_path}"
            )
        return candidates[-1]


_resolver: Optional[DataPathResolver] = None


def set_data_path_resolver(resolver: DataPathResolver) -> None:
    """Set the global data path resolver.

    Parameters
    ----------
    resolver : DataPathResolver
        Resolver used by BIDS helpers to locate source data files.
    """
    global _resolver
    _resolver = resolver


def get_data_path_resolver() -> DataPathResolver:
    """Get the current data path resolver.

    Returns
    -------
    DataPathResolver
        The configured global data path resolver.
    """
    if _resolver is None:
        raise RuntimeError(
            "No DataPathResolver configured. Call set_data_path_resolver() first."
        )
    return _resolver


def _get_resolver() -> DataPathResolver:
    """Get resolver or raise helpful error."""
    if _resolver is None:
        raise RuntimeError(
            "No DataPathResolver configured. "
            "Use bids.set_data_path_resolver() to configure path resolution."
        )
    return _resolver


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
    iq_blocks_per_doppler_frame : int, optional
        Number of IQ blocks integrated into each Doppler frame.
    doppler_frames_per_clutter_window : int, optional
        Number of Doppler frames contributing to each clutter filter window.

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
        iq_blocks_per_doppler_frame: int = IQ_BLOCKS_PER_DOPPLER_FRAME,
        doppler_frames_per_clutter_window: int = DOPPLER_FRAMES_PER_CLUTTER_WINDOW,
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
        iq_blocks_per_doppler_frame : int, optional
            Number of IQ blocks integrated into each Doppler frame.
        doppler_frames_per_clutter_window : int, optional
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


def find_fus_mat(animal: str, date: str, session: int) -> Path:
    """Return the path to the `_fus.mat` file for a recording session.

    Parameters
    ----------
    animal : str
        Animal identifier.
    date : str
        Recording date in `YYYY-MM-DD` format.
    session : int
        Session number.

    Returns
    -------
    pathlib.Path
        Path to the matching `_fus.mat` file.
    """
    resolver = _get_resolver()
    fus_mat_path = resolver.fus_mat(animal, date, session)
    if not fus_mat_path.is_file():
        raise FileNotFoundError(f"_fus.mat not found: {fus_mat_path}")
    return fus_mat_path


def find_timeline_mat(animal: str, date: str, session: int) -> Path:
    """Return the path to the `Timeline.mat` file for a recording session.

    Parameters
    ----------
    animal : str
        Animal identifier.
    date : str
        Recording date in `YYYY-MM-DD` format.
    session : int
        Session number.

    Returns
    -------
    pathlib.Path
        Path to the matching `Timeline.mat` file.
    """
    resolver = _get_resolver()
    timeline_path = resolver.timeline_mat(animal, date, session)
    if not timeline_path.is_file():
        raise FileNotFoundError(f"Timeline.mat not found: {timeline_path}")
    return timeline_path


def find_mot_svd(animal: str, date: str, session: int) -> Path:
    """Return the path to the Facemap motSVD NPZ file for a recording session.

    Parameters
    ----------
    animal : str
        Animal identifier.
    date : str
        Recording date in `YYYY-MM-DD` format.
    session : int
        Session number.

    Returns
    -------
    pathlib.Path
        Path to the matching motSVD archive.
    """
    resolver = _get_resolver()
    mot_svd_path = resolver.mot_svd(animal, date, session)
    if not mot_svd_path.is_file():
        raise FileNotFoundError(f"motSVD file not found: {mot_svd_path}")
    return mot_svd_path


def find_rotary_encoder(animal: str, date: str, session: int) -> Path:
    """Return the path to the rotary encoder file for a recording session.

    Parameters
    ----------
    animal : str
        Animal identifier.
    date : str
        Recording date in `YYYY-MM-DD` format.
    session : int
        Session number.

    Returns
    -------
    pathlib.Path
        Path to the matching rotary encoder file.
    """
    resolver = _get_resolver()
    encoder_path = resolver.rotary_encoder(animal, date, session)
    if not encoder_path.is_file():
        raise FileNotFoundError(f"Rotary encoder file not found: {encoder_path}")
    return encoder_path


def load_sequence_metadata(animal: str, date: str, session: int) -> SequenceMetadata:
    """Load sequence acquisition metadata from the `_fus.mat` HDF5 file.

    Computes TR from block times and voxel dimensions from AUTCMetadata.

    Parameters
    ----------
    animal : str
        Animal identifier.
    date : str
        Recording date in `YYYY-MM-DD` format.
    session : int
        Session number.

    Returns
    -------
    SequenceMetadata
        Metadata extracted from the raw sequence file and derived timing values.
    """
    resolver = _get_resolver()
    fus_mat_path = find_fus_mat(animal, date, session)
    autc_meta = load_autc_metadata(fus_mat_path)
    spatial = compute_spatial_info(autc_meta)
    tr = compute_tr(animal, date, session)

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
        iq_blocks_per_doppler_frame=resolver.iq_blocks_per_doppler_frame,
        doppler_frames_per_clutter_window=resolver.doppler_frames_per_clutter_window,
    )


def load_fusi_as_nifti(
    animal: str, date: str, session: int, tr: Optional[float] = None
) -> nib.Nifti1Image:
    """Load a preprocessed fUSI file and return a NIfTI image.

    Parameters
    ----------
    animal : str
        Animal identifier.
    date : str
        Recording date in YYYY-MM-DD format.
    session : int
        Session number.
    tr : float, optional
        Repetition time in seconds. If not provided, computes from block times.

    Returns
    -------
    nib.Nifti1Image
        4D NIfTI image with correct affine and header.
    """
    resolver = _get_resolver()
    fusi_path = resolver.fusi_npz(animal, date, session)
    if not fusi_path.is_file():
        raise FileNotFoundError(f"fUSI file not found: {fusi_path}")

    meta = load_sequence_metadata(animal, date, session)
    vx = meta.spatial.voxel_dims

    data = np.load(fusi_path, allow_pickle=True)
    power_doppler = data["power_doppler"].transpose(2, 1, 0)[:, :, np.newaxis, :]

    if tr is None:
        tr = meta.tr

    affine = np.diag([vx.x, vx.y, vx.z, 1.0])
    img = nib.Nifti1Image(power_doppler, affine)

    header = img.header
    header.set_zooms([vx.x, vx.y, vx.z, tr])
    header.set_xyzt_units("mm", "sec")
    header["qform_code"] = 1
    header["sform_code"] = 0

    return img


def load_angio_as_nifti(animal: str) -> nib.Nifti1Image:
    """Load the latest reference (angiography) scan and return as a NIfTI image.

    Uses voxel dimensions from the first available functional scan of the animal.

    Parameters
    ----------
    animal : str
        Animal identifier.

    Returns
    -------
    nib.Nifti1Image
        Angiography volume with an affine built from the best available voxel sizes.
    """
    resolver = _get_resolver()
    source_path = resolver.reference_scan(animal)
    data = np.load(source_path, allow_pickle=True)

    candidates = sorted(
        resolver.animal_root(animal).glob("*/**/fUSi_preprocessed_*.npz")
    )
    if candidates:
        first_fusi = candidates[0]
        parts = first_fusi.parent.name.split("_")
        if len(parts) >= 2:
            date = first_fusi.parent.parent.name
            session = int(parts[-1])
            try:
                meta = load_sequence_metadata(animal, date, session)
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
