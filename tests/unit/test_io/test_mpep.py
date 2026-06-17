"""Unit tests for cortexlab_fusi_utils.io.mpep module."""

import numpy as np
import pandas as pd
import pytest

from cortexlab_fusi_utils.io.mpep import (
    load_stimulus_events,
    load_stimulus_protocol,
    load_udp_events,
)


def test_load_udp_events(tmp_path):
    """Raw UDP events are loaded with original strings and tokenized payloads."""
    from scipy.io import savemat

    timeline_path = tmp_path / "Timeline.mat"
    savemat(
        timeline_path,
        {
            "Timeline": {
                "rawDAQTimestamps": np.arange(10, dtype=float),
                "rawDAQData": np.zeros((10, 1), dtype=float),
                "hw": {"inputs": [{"name": "neuralFrames", "arrayColumn": 1}]},
                "mpepUDPEvents": np.array(
                    [
                        "ExpStart CB022 20251007 1",
                        "StimStart CB022 20251007 1 1 3 50",
                        "StimEnd CB022 20251007 1 1 3",
                    ],
                    dtype=object,
                ),
                "mpepUDPTimes": np.array([0.0, 7.0, 11.5], dtype=float),
            }
        },
    )

    events = load_udp_events(timeline_path)

    assert isinstance(events, pd.DataFrame)
    assert len(events) == 3
    assert events.loc[1, "time"] == pytest.approx(7.0)
    assert events.loc[1, "event"] == "StimStart CB022 20251007 1 1 3 50"
    assert events.loc[1, "event_type"] == "StimStart"
    assert events.loc[1, "tokens"] == ["StimStart", "CB022", "20251007", "1", "1", "3", "50"]


def test_load_stimulus_protocol(tmp_path):
    """Protocol.mat is loaded as one row per stimulus definition."""
    from scipy.io import savemat

    protocol_path = tmp_path / "Protocol.mat"
    savemat(
        protocol_path,
        {
            "Protocol": {
                "xfile": "stimKalatsky.x",
                "npars": 3,
                "pars": np.array([[499, 499], [1, -1], [1, 2]], dtype=np.int16),
                "parnames": np.array(["dur", "dir", "ori"], dtype=object),
                "pardefs": np.array(
                    ["duration (s*10)", "direction", "orientation"], dtype=object
                ),
                "animal": "CB022",
                "iseries": "20251007",
                "iexp": 1,
                "nrepeats": 2,
                "seqnums": np.array([[1, 4], [2, 3]], dtype=np.uint8),
            }
        },
    )

    protocol = load_stimulus_protocol(protocol_path)

    assert isinstance(protocol, pd.DataFrame)
    assert list(protocol.columns) == ["trial_type", "xfile", "dur", "dir", "ori"]
    assert protocol.loc[0, "trial_type"] == "1"
    assert protocol.loc[1, "dir"] == -1
    assert protocol.loc[1, "ori"] == 2
    assert protocol.attrs["xfile"] == "stimKalatsky.x"
    assert protocol.attrs["column_descriptions"]["dir"] == "direction"
    assert protocol.attrs["column_descriptions"]["ori"] == "orientation"
    assert np.array_equal(protocol.attrs["seqnums"], np.array([[1, 4], [2, 3]]))


def test_load_stimulus_events(tmp_path):
    """StimStart/StimEnd UDP events are matched into stimulus epochs."""
    from scipy.io import savemat

    timeline_path = tmp_path / "Timeline.mat"
    savemat(
        timeline_path,
        {
            "Timeline": {
                "rawDAQTimestamps": np.arange(10, dtype=float),
                "rawDAQData": np.zeros((10, 1), dtype=float),
                "hw": {"inputs": [{"name": "neuralFrames", "arrayColumn": 1}]},
                "mpepUDPEvents": np.array(
                    [
                        "ExpStart CB022 20251007 1",
                        "StimStart CB022 20251007 1 1 3 50",
                        "StimEnd CB022 20251007 1 1 3",
                        "StimStart CB022 20251007 1 2 4 50",
                        "StimEnd CB022 20251007 1 2 4",
                    ],
                    dtype=object,
                ),
                "mpepUDPTimes": np.array([0.0, 7.0, 11.5, 15.0, 20.25], dtype=float),
            }
        },
    )

    events = load_stimulus_events(timeline_path, onset_reference_time=5.0)

    assert isinstance(events, pd.DataFrame)
    assert len(events) == 2
    assert events.loc[0, "onset"] == pytest.approx(2.0)
    assert events.loc[0, "duration"] == pytest.approx(4.5)
    assert events.loc[0, "trial_type"] == "3"
    assert events.loc[0, "software_onset"] == pytest.approx(2.0)
    assert events.loc[0, "software_duration"] == pytest.approx(4.5)
    assert np.isnan(events.loc[0, "hardware_onset"])
    assert np.isnan(events.loc[0, "hardware_duration"])
    assert events.loc[0, "timing_source"] == "software"
    assert "column_descriptions" in events.attrs
    assert "onset" in events.attrs["column_descriptions"]
    assert events.loc[0, "block_repeat"] == "1"
    assert events.loc[0, "stimulus_duration_code"] == "50"
    assert events.loc[1, "onset"] == pytest.approx(10.0)
    assert events.loc[1, "duration"] == pytest.approx(5.25)


def test_load_stimulus_events_aligned_to_photodiode(tmp_path):
    """Stimulus times can be refined using the Timeline photodiode signal."""
    from scipy.io import savemat

    timeline_path = tmp_path / "Timeline.mat"
    timestamps = np.arange(0, 30, 0.001, dtype=float)
    photodiode = np.zeros_like(timestamps)
    photodiode[7100:11500] = 2.0
    photodiode[15100:20200] = 2.0

    savemat(
        timeline_path,
        {
            "Timeline": {
                "rawDAQTimestamps": timestamps,
                "rawDAQData": photodiode.reshape(-1, 1),
                "hw": {"inputs": [{"name": "photoDiode", "arrayColumn": 1}]},
                "mpepUDPEvents": np.array(
                    [
                        "ExpStart CB022 20251007 1",
                        "StimStart CB022 20251007 1 1 3 50",
                        "StimEnd CB022 20251007 1 1 3",
                        "StimStart CB022 20251007 1 2 4 50",
                        "StimEnd CB022 20251007 1 2 4",
                    ],
                    dtype=object,
                ),
                "mpepUDPTimes": np.array([0.0, 7.0, 11.5, 15.0, 20.25], dtype=float),
            }
        },
    )

    events = load_stimulus_events(
        timeline_path,
        onset_reference_time=5.0,
        timing_source="photodiode",
    )

    assert len(events) == 2
    assert events.loc[0, "software_onset"] == pytest.approx(2.0)
    assert events.loc[0, "software_duration"] == pytest.approx(4.5)
    assert events.loc[0, "hardware_onset"] == pytest.approx(2.1)
    assert events.loc[0, "hardware_duration"] == pytest.approx(4.4)
    assert events.loc[0, "timing_source"] == "photodiode"
    assert events.loc[0, "onset"] == pytest.approx(2.1)
    assert events.loc[0, "duration"] == pytest.approx(4.4)
    assert events.loc[1, "hardware_onset"] == pytest.approx(10.1)
    assert events.loc[1, "hardware_duration"] == pytest.approx(5.1)


def test_load_stimulus_events_with_protocol_merge(tmp_path):
    """Protocol parameters can be merged into the stimulus event table."""
    from scipy.io import savemat

    timeline_path = tmp_path / "Timeline.mat"
    protocol_path = tmp_path / "Protocol.mat"

    savemat(
        timeline_path,
        {
            "Timeline": {
                "rawDAQTimestamps": np.arange(10, dtype=float),
                "rawDAQData": np.zeros((10, 1), dtype=float),
                "hw": {"inputs": [{"name": "neuralFrames", "arrayColumn": 1}]},
                "mpepUDPEvents": np.array(
                    [
                        "ExpStart CB022 20251007 1",
                        "StimStart CB022 20251007 1 1 1 499",
                        "StimEnd CB022 20251007 1 1 1",
                        "StimStart CB022 20251007 1 1 2 499",
                        "StimEnd CB022 20251007 1 1 2",
                    ],
                    dtype=object,
                ),
                "mpepUDPTimes": np.array([0.0, 7.0, 11.5, 15.0, 20.25], dtype=float),
            }
        },
    )
    savemat(
        protocol_path,
        {
            "Protocol": {
                "xfile": "stimKalatsky.x",
                "npars": 3,
                "pars": np.array([[499, 499], [1, -1], [1, 2]], dtype=np.int16),
                "parnames": np.array(["dur", "dir", "ori"], dtype=object),
                "pardefs": np.array(
                    ["duration (s*10)", "direction", "orientation"], dtype=object
                ),
                "animal": "CB022",
                "iseries": "20251007",
                "iexp": 1,
                "nrepeats": 1,
                "seqnums": np.array([1, 2], dtype=np.uint8),
            }
        },
    )

    events = load_stimulus_events(timeline_path, protocol_path=protocol_path)

    assert list(events.columns[-4:]) == ["xfile", "dur", "dir", "ori"]
    assert events.loc[0, "xfile"] == "stimKalatsky.x"
    assert events.loc[0, "dir"] == 1
    assert events.loc[1, "ori"] == 2
    assert events.attrs["xfile"] == "stimKalatsky.x"
    assert events.attrs["column_descriptions"]["source_event"].startswith("Original")
    assert events.attrs["column_descriptions"]["dir"] == "direction"
