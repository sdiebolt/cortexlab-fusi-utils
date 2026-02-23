"""Unit tests for cortexlab_fusi_utils.io.doric module."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from cortexlab_fusi_utils.io.doric import load_doric


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_flipper(
    n_samples: int, pulse_onsets: list[int], pulse_width: int = 50
) -> np.ndarray:
    """Binary flipper with pulses at the given onset sample indices."""
    sig = np.zeros(n_samples, dtype=np.float64)
    for onset in pulse_onsets:
        sig[onset : onset + pulse_width] = 1.0
    return sig


def _make_alternating_leds(
    n_samples: int, period: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Return a pair of non-overlapping binary LED control signals.

    The 465 nm LED is on for the first half of each period; the 405 nm LED is on
    for the second half.
    """
    led_465 = np.zeros(n_samples, dtype=np.float64)
    led_405 = np.zeros(n_samples, dtype=np.float64)
    half = period // 2
    for start in range(0, n_samples - period, period):
        led_465[start : start + half] = 1.0
        led_405[start + half : start + period] = 1.0
    return led_465, led_405


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_doric_file(tmp_path: Path) -> Path:
    """Minimal mock .doric file with realistic LED-multiplexed data."""
    file_path = tmp_path / "test.doric"

    n = 2000
    period = 20  # 10 samples per channel per cycle
    led_465, led_405 = _make_alternating_leds(n, period)

    # Raw signal: ~1.0 during 465 nm periods, ~0.5 during 405 nm periods.
    rng = np.random.default_rng(0)
    raw = np.where(led_465 > 0, 1.0, 0.5) + 0.01 * rng.standard_normal(n)

    time_data = np.arange(n, dtype=np.float64) / 200.0  # 200 Hz
    flipper = _make_flipper(n, [200, 600, 1000, 1400])

    with h5py.File(file_path, "w") as f:
        series = f.create_group("DataAcquisition/FPConsole/Signals/Series0001")

        analog_in = series.create_group("AnalogIn")
        analog_in.create_dataset("Time", data=time_data)
        ain01 = analog_in.create_dataset("AIN01", data=raw)
        ain01.attrs["Description"] = "470nm GCaMP"

        analog_out = series.create_group("AnalogOut")
        aout01 = analog_out.create_dataset("AOUT01", data=led_465)
        aout01.attrs["Description"] = "465nm LED"
        aout02 = analog_out.create_dataset("AOUT02", data=led_405)
        aout02.attrs["Description"] = "405nm LED"

        digital_io = series.create_group("DigitalIO")
        digital_io.create_dataset("DIO01", data=flipper)

    return file_path


@pytest.fixture
def mock_timeline_factory(tmp_path: Path):
    """Return a factory ``(pulse_onsets) -> timeline_path``.

    Creates a Timeline.mat with a flipper channel at 200 Hz (matching Doric fixture).
    """
    timeline_path = tmp_path / "Timeline.mat"

    def make(pulse_onsets: list[int] = (200, 600, 1000, 1400)) -> Path:  # type: ignore[assignment]
        n = 2000
        flipper_raw = _make_flipper(n, list(pulse_onsets)) * 5.0  # 5 V TTL
        timestamps = np.arange(n, dtype=np.float64) / 200.0
        mock_data = {
            "Timeline": {
                "rawDAQTimestamps": timestamps,
                "rawDAQData": flipper_raw.reshape(-1, 1),
                "hw": {"inputs": [{"name": "flipper", "arrayColumn": 1}]},
            }
        }
        savemat(str(timeline_path), mock_data)
        return timeline_path

    return make


# ---------------------------------------------------------------------------
# Tests — basic loading
# ---------------------------------------------------------------------------


class TestLoadDoricBasic:
    """load_doric basic functionality (Timeline required)."""

    def test_output_structure(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """Return value is a DataFrame with the expected columns and index name."""
        timeline_path = mock_timeline_factory()
        df = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=False,
        )
        assert isinstance(df, pd.DataFrame)
        assert df.index.name == "time"
        assert list(df.columns) == ["signal_465", "signal_405"]
        assert len(df["signal_465"]) == len(df.index)
        assert len(df["signal_405"]) == len(df.index)

    def test_demultiplexed_signal_values(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """Demultiplexed signals reflect the known fixture raw values.

        The fixture raw signal is ~1.0 during 465 nm periods and ~0.5 during 405 nm
        periods (with tiny Gaussian noise of std=0.01), so the demultiplexed channel
        means should be close to those values.
        """
        timeline_path = mock_timeline_factory()
        df = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=False,
        )
        np.testing.assert_allclose(np.mean(df["signal_465"]), 1.0, atol=0.05)
        np.testing.assert_allclose(np.mean(df["signal_405"]), 0.5, atol=0.05)

    def test_correct_photobleaching_preserves_channel_ordering(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """After photobleaching correction, signal_465 is higher than signal_405.

        The 465 nm channel receives roughly twice the raw fluorescence of the
        405 nm (isosbestic) channel, so the corrected signal mean should still
        be higher.
        """
        timeline_path = mock_timeline_factory()
        df = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=True,
        )
        assert len(df) > 0
        assert np.mean(df["signal_465"]) > np.mean(df["signal_405"])

    def test_missing_file_raises(self, tmp_path: Path, mock_timeline_factory) -> None:
        """FileNotFoundError for a non-existent path."""
        timeline_path = mock_timeline_factory()
        with pytest.raises(FileNotFoundError):
            load_doric(
                tmp_path / "nonexistent.doric",
                signal_name="AIN01",
                timeline_path=timeline_path,
            )

    def test_missing_signal_raises(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """KeyError when signal_name is not in the file."""
        timeline_path = mock_timeline_factory()
        with pytest.raises(KeyError, match="AIN99"):
            load_doric(
                mock_doric_file,
                signal_name="AIN99",
                timeline_path=timeline_path,
                correct_photobleaching=False,
            )

    def test_empty_hdf5_raises(self, tmp_path: Path, mock_timeline_factory) -> None:
        """KeyError when the expected HDF5 structure is absent."""
        timeline_path = mock_timeline_factory()
        empty = tmp_path / "empty.doric"
        with h5py.File(empty, "w"):
            pass
        with pytest.raises(KeyError, match="Expected data structure not found"):
            load_doric(empty, signal_name="AIN01", timeline_path=timeline_path)

    def test_no_time_vector_raises(self, tmp_path: Path, mock_timeline_factory) -> None:
        """ValueError when AnalogIn has no Time dataset."""
        timeline_path = mock_timeline_factory()
        bad = tmp_path / "no_time.doric"
        with h5py.File(bad, "w") as f:
            series = f.create_group("DataAcquisition/FPConsole/Signals/Series0001")
            analog_in = series.create_group("AnalogIn")
            analog_in.create_dataset("AIN01", data=np.zeros(100))
        with pytest.raises(ValueError, match="No time vector found"):
            load_doric(bad, signal_name="AIN01", timeline_path=timeline_path)


# ---------------------------------------------------------------------------
# Tests — target_times binning
# ---------------------------------------------------------------------------


class TestLoadDoricTargetTimes:
    """load_doric with target_times binning."""

    def test_index_equals_target_times(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """DataFrame index equals target_times exactly."""
        timeline_path = mock_timeline_factory()
        target = np.linspace(1.0, 8.0, 15)
        df = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=False,
            target_times=target,
        )
        np.testing.assert_array_equal(df.index.to_numpy(), target)
        assert len(df) == len(target)


# ---------------------------------------------------------------------------
# Tests — Timeline alignment
# ---------------------------------------------------------------------------


class TestLoadDoricWithTimeline:
    """load_doric with Timeline alignment."""

    def test_missing_flipper_signal_raises(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """ValueError when named flipper digital channel is absent."""
        timeline_path = mock_timeline_factory()
        with pytest.raises(ValueError, match="Flipper signal 'DIO99' not found"):
            load_doric(
                mock_doric_file,
                signal_name="AIN01",
                timeline_path=timeline_path,
                flipper_signal_name="DIO99",
            )

    def test_missing_flipper_channel_in_timeline_raises(
        self, mock_doric_file: Path, tmp_path: Path
    ) -> None:
        """KeyError when flipper channel is absent from Timeline hw.inputs."""
        mock_data = {
            "Timeline": {
                "rawDAQTimestamps": np.arange(2000, dtype=np.float64) / 200.0,
                "rawDAQData": np.zeros((2000, 1)),
                "hw": {"inputs": [{"name": "neuralFrames", "arrayColumn": 1}]},
            }
        }
        timeline_path = tmp_path / "Timeline_bad.mat"
        savemat(str(timeline_path), mock_data)
        with pytest.raises(KeyError, match="'flipper'"):
            load_doric(
                mock_doric_file,
                signal_name="AIN01",
                timeline_path=timeline_path,
            )

    def test_missing_timeline_file_raises(
        self, mock_doric_file: Path, tmp_path: Path
    ) -> None:
        """ValueError when the Timeline file does not exist."""
        with pytest.raises(
            ValueError, match="timeline_path argument must be a valid file path"
        ):
            load_doric(
                mock_doric_file,
                signal_name="AIN01",
                timeline_path=tmp_path / "nonexistent.mat",
            )

    def test_pulse_count_mismatch_warns(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """UserWarning is issued when switch counts differ, but alignment succeeds."""
        # Timeline has 3 pulses, Doric fixture has 4.
        timeline_path = mock_timeline_factory(pulse_onsets=[200, 600, 1000])
        with pytest.warns(UserWarning, match="Flipper switch count mismatch"):
            df = load_doric(
                mock_doric_file,
                signal_name="AIN01",
                timeline_path=timeline_path,
                correct_photobleaching=False,
            )
        assert len(df) > 0

    def test_timeline_with_target_times(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """Combining Timeline alignment with target_times binning works."""
        timeline_path = mock_timeline_factory()
        target = np.linspace(1.0, 7.0, 10)
        df = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=False,
            target_times=target,
        )
        np.testing.assert_array_equal(df.index.to_numpy(), target)
        assert len(df["signal_465"]) == len(target)


# ---------------------------------------------------------------------------
# Tests — discard_initial_duration
# ---------------------------------------------------------------------------


class TestLoadDoricDiscardInitialDuration:
    """load_doric with discard_initial_duration."""

    def test_discard_reduces_output_length(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """Discarding initial samples produces fewer output rows."""
        timeline_path = mock_timeline_factory()
        df_full = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=False,
        )
        with pytest.warns(UserWarning, match="Flipper switch count mismatch"):
            df_discarded = load_doric(
                mock_doric_file,
                signal_name="AIN01",
                timeline_path=timeline_path,
                correct_photobleaching=False,
                discard_initial_duration=2.0,
            )
        assert len(df_discarded) < len(df_full)

    def test_discard_removes_early_timestamps(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """Output ends earlier when initial samples (including flipper pulses) are discarded.

        Discarding the first 2 s of the raw Doric recording removes the first
        flipper pulse (at t=1 s), which shifts the aligned overlap window
        forward in Timeline time and shortens the output.
        """
        timeline_path = mock_timeline_factory()
        df_full = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=False,
        )
        with pytest.warns(UserWarning, match="Flipper switch count mismatch"):
            df_discarded = load_doric(
                mock_doric_file,
                signal_name="AIN01",
                timeline_path=timeline_path,
                correct_photobleaching=False,
                discard_initial_duration=2.0,
            )
        assert df_discarded.index.max() < df_full.index.max()

    def test_zero_discard_unchanged(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """discard_initial_duration=0.0 produces the same result as the default."""
        timeline_path = mock_timeline_factory()
        df_default = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=False,
        )
        df_zero = load_doric(
            mock_doric_file,
            signal_name="AIN01",
            timeline_path=timeline_path,
            correct_photobleaching=False,
            discard_initial_duration=0.0,
        )
        pd.testing.assert_frame_equal(df_default, df_zero)

    def test_discard_exceeding_duration_raises(
        self, mock_doric_file: Path, mock_timeline_factory
    ) -> None:
        """ValueError when discard_initial_duration exceeds recording length."""
        timeline_path = mock_timeline_factory()
        with pytest.raises(ValueError, match="discard_initial_duration"):
            load_doric(
                mock_doric_file,
                signal_name="AIN01",
                timeline_path=timeline_path,
                correct_photobleaching=False,
                discard_initial_duration=9999.0,
            )
