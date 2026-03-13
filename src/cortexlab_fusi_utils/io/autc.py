"""Loading utilities for CortexLab AUTC fUSI rig acquisition metadata."""

from pathlib import Path
from typing import TypedDict

import h5py as h5
import numpy as np
import numpy.typing as npt

from cortexlab_fusi_utils.io.utils import check_path

__all__ = ["AUTCMetadata", "load_autc_metadata"]


class AUTCMetadata(TypedDict):
    """Metadata extracted from an AUTC MAT file.

    Attributes
    ----------
    lateral_coords : numpy.ndarray
        Lateral coordinates in millimeters.
    axial_coords : numpy.ndarray
        Axial (depth) coordinates in millimeters.
    transmit_frequency : float
        Central frequency of the ultrasound probe in hertz.
    probe_n_elements : int
        Number of probe transducer elements.
    probe_pitch : float
        Inter-element pitch of the probe in millimeters.
    speed_of_sound : float
        Speed of sound in meters per second.
    plane_wave_angles : numpy.ndarray
        Angles at which tilted plane waves are emitted in degrees.
    compound_sampling_frequency : float
        Sampling frequency of the compounded frames in hertz.
    pulse_repetition_frequency : float
        Single plane wave pulse repetition frequency in hertz.
    """

    lateral_coords: npt.NDArray[np.float64]
    axial_coords: npt.NDArray[np.float64]
    transmit_frequency: float
    probe_n_elements: int
    probe_pitch: float
    speed_of_sound: float
    plane_wave_angles: npt.NDArray[np.float64]
    compound_sampling_frequency: float
    pulse_repetition_frequency: float


def load_autc_metadata(meta_path: str | Path) -> AUTCMetadata:
    """Load acquisition metadata from a CortexLab AUTC fUSI rig MAT file.

    This function reads the rig-specific MAT file (v7.3 / HDF5 format) produced by
    the CortexLab AUTC fUSI rig and extracts the spatial coordinates, probe
    parameters, and acquisition parameters used by confusius and related pipelines.
    The internal HDF5 structure (``doppler/params/parSeq`` and its field names) is
    specific to this rig and may not match MAT files produced by other AUTC setups.

    Parameters
    ----------
    meta_path : str or pathlib.Path
        Path to the CortexLab AUTC fUSI rig sequence parameter file
        (MAT v7.3 / HDF5 format, typically named ``*_fus.mat``).

    Returns
    -------
    AUTCMetadata
        Dictionary containing the extracted metadata fields.

    Raises
    ------
    FileNotFoundError
        If `meta_path` does not exist or is not a file.
    """
    meta_path = check_path(meta_path, label="meta_path", type="file")

    with h5.File(meta_path, "r") as f:
        doppler = f["doppler"]
        assert isinstance(doppler, h5.Group)
        params = doppler["params"]
        assert isinstance(params, h5.Group)
        par_seq = params["parSeq"]
        assert isinstance(par_seq, h5.Group)
        hq = par_seq["HQ"]
        assert isinstance(hq, h5.Group)

        # Spatial coordinates, already in millimeters.
        lateral_coords = np.array(doppler["xAxis"][:]).flatten()
        axial_coords = np.array(doppler["zAxis"][:]).flatten()

        # Transmit frequency: MAT file stores MHz, convert to Hz.
        transmit_frequency = float(np.array(par_seq["TF"][:]).item()) * 1e6

        # Number of probe elements and inter-element pitch (mm, no conversion needed).
        probe_n_elements = int(
            np.array(par_seq["Tne"][:]).item()  # codespell:ignore
        )
        probe_pitch = float(np.array(par_seq["Tdx"][:]).item())

        # Speed of sound: MAT file stores mm/µs, convert to m/s.
        speed_of_sound = float(np.array(par_seq["c"][:]).item()) * 1e3

        # Plane wave angles in degrees.
        plane_wave_angles = np.array(hq["angles"][:]).flatten()

        # Compound frame period in seconds, convert to Hz.
        compound_sampling_frequency = float(1.0 / np.array(doppler["dtBF"][:]).item())

        # Single plane wave period in seconds, convert to Hz.
        pulse_repetition_frequency = float(
            1.0 / np.array(doppler["dtSinglePlanewave"][:]).item()
        )

    return AUTCMetadata(
        lateral_coords=lateral_coords,
        axial_coords=axial_coords,
        transmit_frequency=transmit_frequency,
        probe_n_elements=probe_n_elements,
        probe_pitch=probe_pitch,
        speed_of_sound=speed_of_sound,
        plane_wave_angles=plane_wave_angles,
        compound_sampling_frequency=compound_sampling_frequency,
        pulse_repetition_frequency=pulse_repetition_frequency,
    )
