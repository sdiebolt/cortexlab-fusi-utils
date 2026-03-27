"""Loading utilities for fUSI-related data."""

__all__ = [
    # AUTC metadata loader.
    "AUTCMetadata",
    "load_autc_metadata",
    # Doric fiber photometry loaders.
    "load_doric",
    # Timeline utilities.
    "load_iq_block_times",
    "load_timeline_data",
    "load_camera_frame_times",
    "TimelineDataDict",
    # Behavioral loaders.
    "load_wheel_velocity",
    "load_pupil_size",
    "load_eye_position",
    "load_motion_svd",
    # Derived metrics.
    "compute_eye_movement",
    "compute_whisking",
    # Utilities.
    "check_path",
]

from .autc import AUTCMetadata, load_autc_metadata
from .behavior import (
    load_eye_position,
    load_motion_svd,
    load_pupil_size,
    load_wheel_velocity,
)
from ..behavior.whisking import compute_whisking
from ..behavior.eye import compute_eye_movement
from .doric import load_doric
from .timeline import (
    TimelineDataDict,
    load_camera_frame_times,
    load_iq_block_times,
    load_timeline_data,
)
from .utils import check_path
