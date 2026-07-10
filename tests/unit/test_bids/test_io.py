"""Unit tests for cortexlab_fusi_utils.bids.io camera discovery helpers."""

import numpy as np
import pytest

from cortexlab_fusi_utils.bids import io as bids_io


def _create_mot_svd_file(path):
    np.savez(path, motion_tc=np.zeros((5, 2)))


def test_find_mot_svd_files_returns_available_cameras(monkeypatch, tmp_path):
    """Available motSVD files are returned in resolver priority order."""
    animal = "ALD001"
    date = "2026-01-01"
    experiment_id = 1
    session_path = tmp_path / animal / date / str(experiment_id)
    session_path.mkdir(parents=True)

    right_path = session_path / f"{date}_{experiment_id}_{animal}_eyeCamRight_motSVD.npz"
    front_path = session_path / f"{date}_{experiment_id}_{animal}_frontCam_motSVD.npz"
    _create_mot_svd_file(right_path)
    _create_mot_svd_file(front_path)

    resolver = bids_io.DataPathResolver(
        animal_data_path_func=lambda animal_id: tmp_path / animal_id,
        iq_blocks_per_doppler_frame=5,
        doppler_frames_per_clutter_window=50,
        camera_names=("eyeCamRight", "eyeCamLeft", "frontCam"),
    )
    monkeypatch.setattr(bids_io, "_resolver", resolver)

    found = bids_io.find_mot_svd_files(
        animal=animal,
        date=date,
        experiment_id=experiment_id,
    )

    assert list(found.keys()) == ["eyeCamRight", "frontCam"]
    assert found["eyeCamRight"] == right_path
    assert found["frontCam"] == front_path


def test_find_mot_svd_files_raises_if_no_camera_file(monkeypatch, tmp_path):
    """An informative FileNotFoundError is raised when no motSVD exists."""
    animal = "ALD001"
    date = "2026-01-01"
    experiment_id = 1
    (tmp_path / animal / date / str(experiment_id)).mkdir(parents=True)

    resolver = bids_io.DataPathResolver(
        animal_data_path_func=lambda animal_id: tmp_path / animal_id,
        iq_blocks_per_doppler_frame=5,
        doppler_frames_per_clutter_window=50,
        camera_names=("eyeCamRight", "eyeCamLeft"),
    )
    monkeypatch.setattr(bids_io, "_resolver", resolver)

    with pytest.raises(FileNotFoundError, match="Searched cameras"):
        bids_io.find_mot_svd_files(
            animal=animal,
            date=date,
            experiment_id=experiment_id,
        )
