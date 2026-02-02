# Changelog

## [Unreleased]

### Added
- `load_timeline_data()` function to extract raw DAQ data directly from Timeline.mat (timestamps, input channels, and DAQ data)
- Comprehensive tests for `load_timeline_data()` and `load_wheel_velocity()`

### Changed
- `load_wheel_velocity()` now accepts `timeline_path` parameter instead of `synchronization_path`
- Wheel velocity loading no longer requires the `AlignedTimesVideofUS.npy` file
- All timing information is now extracted directly from `Timeline.mat`

### Removed
- Dependency on `AlignedTimesVideofUS.npy` for wheel velocity loading
- `load_timeline_sync()` function (replaced by `load_timeline_data()`)

### Migration Guide

**Before:**
```python
from cortexlab_fusi_utils.io.behavior import load_timeline_sync, load_wheel_velocity

# Required AlignedTimesVideofUS.npy file.
sync = load_timeline_sync("AlignedTimesVideofUS.npy")
wheel_velocity = load_wheel_velocity(
    rotary_encoder_path="rotaryEncoder.raw.npy",
    synchronization_path="AlignedTimesVideofUS.npy",
    target_times=fusi_times,
)
```

**After:**
```python
from cortexlab_fusi_utils.io import load_iq_block_times
from cortexlab_fusi_utils.io.behavior import load_wheel_velocity

# Only Timeline.mat is needed.
fusi_times = load_iq_block_times("Timeline.mat")
wheel_velocity = load_wheel_velocity(
    rotary_encoder_path="rotaryEncoder.raw.npy",
    timeline_path="Timeline.mat",
    target_times=fusi_times,
)
```

## Notes

The new implementation extracts timing information directly from the Timeline.mat file, which contains:
- `rawDAQTimestamps`: timestamps for all DAQ samples (used for wheel timing)
- `neuralFrames` channel in `rawDAQData`: TTL pulses marking fUSI block onsets

This eliminates the need to maintain separate alignment files and simplifies the data loading workflow.
