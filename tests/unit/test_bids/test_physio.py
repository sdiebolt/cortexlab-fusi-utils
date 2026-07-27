"""Unit tests for cortexlab_fusi_utils.bids.physio camera handling."""

from pathlib import Path

import numpy as np
import pandas as pd

from cortexlab_fusi_utils.bids import io as bids_io
from cortexlab_fusi_utils.bids import physio as bids_physio


def _create_eye_mot_svd(path: Path) -> None:
    np.savez(
        path,
        motion_tc=np.zeros((3, 2)),
        pupil_pos=np.zeros((3, 2)),
        pupil_size=np.ones(3),
    )


def _create_front_mot_svd(path: Path) -> None:
    np.savez(path, motion_tc=np.zeros((3, 2)))


def test_convert_physio_recording_combines_eye_cameras(monkeypatch, tmp_path):
    """Eye cameras are combined for pupil and used for whisking."""
    animal = "ALD001"
    date = "2026-01-01"
    experiment_id = 1
    bids_stem = "sub-ALD001_ses-0001_task-awake_acq-ref01"

    right_path = tmp_path / "right_motSVD.npz"
    left_path = tmp_path / "left_motSVD.npz"
    _create_eye_mot_svd(right_path)
    _create_eye_mot_svd(left_path)

    locator = bids_io.RecordingLocator(server_root=tmp_path)

    monkeypatch.setattr(
        bids_physio, "find_timeline_mat", lambda *_: tmp_path / "Timeline.mat"
    )

    def _missing_rotary(*_args, **_kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(bids_physio, "find_rotary_encoder", _missing_rotary)
    monkeypatch.setattr(
        bids_physio,
        "find_mot_svd_files",
        lambda *_args, **_kwargs: {
            "eyeCamRight": right_path,
            "eyeCamLeft": left_path,
        },
    )

    def _load_eye_position(camera_file_path, timeline_path):
        index = pd.Index(np.array([0.0, 1.0, 2.0]), name="time")
        if "right" in str(camera_file_path):
            return pd.DataFrame(
                {"x": [0.0, 1.0, 2.0], "y": [0.0, 0.0, 0.0]}, index=index
            )
        return pd.DataFrame({"x": [2.0, 1.0, 0.0], "y": [0.0, 0.0, 0.0]}, index=index)

    def _load_pupil_size(camera_file_path, timeline_path, normalize_by_median=True):
        index = pd.Index(np.array([0.0, 1.0, 2.0]), name="time")
        if "right" in str(camera_file_path):
            values = np.array([1.0, 1.0, 1.0])
        else:
            values = np.array([3.0, 3.0, 3.0])
        return pd.DataFrame({"pupil_size": values}, index=index)

    def _load_motion_svd(camera_file_path, timeline_path):
        index = pd.Index(np.array([0.0, 1.0, 2.0]), name="time")
        if "right" in str(camera_file_path):
            values = np.array([[-0.8], [0.0], [0.8]])
        else:
            values = np.array([[0.8], [0.0], [-0.8]])
        return pd.DataFrame(values, columns=["component_0"], index=index)

    monkeypatch.setattr(bids_physio, "load_eye_position", _load_eye_position)
    monkeypatch.setattr(bids_physio, "load_pupil_size", _load_pupil_size)
    monkeypatch.setattr(bids_physio, "load_motion_svd", _load_motion_svd)

    saved_outputs = {}

    def _capture_save(data, timestamps, columns, output_path, column_metadata=None):
        saved_outputs[output_path.name] = {
            "data": np.asarray(data),
            "timestamps": np.asarray(timestamps),
            "columns": columns,
            "column_metadata": column_metadata,
        }

    monkeypatch.setattr(bids_physio, "save_physio_bids", _capture_save)

    bids_physio.convert_physio_recording(
        locator,
        animal=animal,
        date=date,
        experiment_id=experiment_id,
        bids_stem=bids_stem,
        bids_root=tmp_path,
    )

    eye_output = saved_outputs[f"{bids_stem}_recording-eye_physio"]
    whisking_output = saved_outputs[f"{bids_stem}_recording-whisking_physio"]

    assert eye_output["columns"] == ["eye_movement", "pupil_size"]
    np.testing.assert_allclose(eye_output["data"][:, 1], np.array([2.0, 2.0, 2.0]))
    assert eye_output["column_metadata"]["pupil_size"]["SourceCameras"] == [
        "eyeCamRight",
        "eyeCamLeft",
    ]

    assert whisking_output["columns"] == ["whisking"]
    assert whisking_output["column_metadata"]["whisking"]["SourceCameras"] == [
        "eyeCamRight",
        "eyeCamLeft",
    ]


def test_convert_physio_recording_falls_back_to_front_camera(monkeypatch, tmp_path):
    """Whisking falls back to frontCam when eye cameras are unavailable."""
    animal = "ALD001"
    date = "2026-01-01"
    experiment_id = 1
    bids_stem = "sub-ALD001_ses-0001_task-awake_acq-ref01"

    front_path = tmp_path / "front_motSVD.npz"
    _create_front_mot_svd(front_path)

    locator = bids_io.RecordingLocator(server_root=tmp_path)

    monkeypatch.setattr(
        bids_physio, "find_timeline_mat", lambda *_: tmp_path / "Timeline.mat"
    )

    def _missing_rotary(*_args, **_kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(bids_physio, "find_rotary_encoder", _missing_rotary)
    monkeypatch.setattr(
        bids_physio,
        "find_mot_svd_files",
        lambda *_args, **_kwargs: {"frontCam": front_path},
    )

    def _load_motion_svd(camera_file_path, timeline_path):
        index = pd.Index(np.array([0.0, 1.0, 2.0]), name="time")
        values = np.array([[0.0], [0.5], [1.0]])
        return pd.DataFrame(values, columns=["component_0"], index=index)

    monkeypatch.setattr(bids_physio, "load_motion_svd", _load_motion_svd)

    saved_outputs = {}

    def _capture_save(data, timestamps, columns, output_path, column_metadata=None):
        saved_outputs[output_path.name] = {
            "data": np.asarray(data),
            "timestamps": np.asarray(timestamps),
            "columns": columns,
            "column_metadata": column_metadata,
        }

    monkeypatch.setattr(bids_physio, "save_physio_bids", _capture_save)

    bids_physio.convert_physio_recording(
        locator,
        animal=animal,
        date=date,
        experiment_id=experiment_id,
        bids_stem=bids_stem,
        bids_root=tmp_path,
    )

    assert f"{bids_stem}_recording-eye_physio" not in saved_outputs
    whisking_output = saved_outputs[f"{bids_stem}_recording-whisking_physio"]
    assert whisking_output["columns"] == ["whisking"]
    assert whisking_output["column_metadata"]["whisking"]["SourceCameras"] == [
        "frontCam"
    ]
