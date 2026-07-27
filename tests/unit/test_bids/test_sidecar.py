"""Unit tests for cortexlab_fusi_utils.bids.sidecar timing helpers."""

from types import SimpleNamespace

import numpy as np

from cortexlab_fusi_utils.bids import io as bids_io
from cortexlab_fusi_utils.bids import sidecar as bids_sidecar


def test_build_functional_sidecar_ignores_incomplete_trailing_iq_blocks(
    monkeypatch, tmp_path
):
    """VolumeTiming keeps only complete IQ-block groups."""
    monkeypatch.setattr(bids_sidecar, "find_timeline_mat", lambda *_: "Timeline.mat")
    monkeypatch.setattr(
        "cortexlab_fusi_utils.io.load_iq_block_times",
        lambda *_args, **_kwargs: np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
    )
    monkeypatch.setattr(
        bids_sidecar, "build_sequence_sidecar", lambda *_args, **_kwargs: {}
    )

    meta = SimpleNamespace(
        iq_blocks_per_doppler_frame=3,
        power_doppler_integration_duration=0.3,
    )

    sidecar = bids_sidecar.build_functional_sidecar(
        meta, bids_io.RecordingLocator(server_root=tmp_path), "ALD001", "2026-01-01", 1
    )

    assert sidecar["VolumeTiming"] == [0.0, 0.3]
