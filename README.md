# Cortexlab Python Utilities for Functional Ultrasound Imaging

This repository contains a collection of Python utilities for loading and processing
tasks that are specific to the Cortexlab's functional ultrasound imaging (fUSI) rig.
This includes functions for loading behavioral recordings and synchronizing fUSI data
with behavioral data. Meanwhile, all general-purpose features have been implemented in
the [ConfUSIus](https://github.com/sdiebolt/confusius) package.

## Features

- **Load fUSI acquisition times directly from Timeline.mat** - Extract IQ block timing
  without needing intermediate alignment files
- **Load Timeline timestamps** - Access the raw DAQ timestamps for custom synchronization
- **Load wheel velocity data** - Process rotary encoder data and bin it to fUSI frame times

## Quick Start

```python
from cortexlab_fusi_utils.io import load_iq_block_times
from cortexlab_fusi_utils.io.behavior import load_wheel_velocity

# Load fUSI acquisition times from Timeline.mat.
fusi_block_times = load_iq_block_times("path/to/Timeline.mat")

# Load wheel velocity binned to fUSI frame times.
wheel_velocity = load_wheel_velocity(
    rotary_encoder_path="path/to/rotaryEncoder.raw.npy",
    timeline_path="path/to/Timeline.mat",
    target_times=fusi_block_times,
)
```
