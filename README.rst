|version| |python| |ruff| |ty| |uv| |codecov|

.. |version| image:: https://img.shields.io/badge/version-0.0.1-orange.svg
    :target: https://github.com/sdiebolt/cortexlab-fusi-utils/
    :alt: Cortexlab fUSI Utilities version

.. |python| image:: https://img.shields.io/badge/python-3.13%20%7C%203.14-blue.svg
    :target: https://www.python.org/
    :alt: Python

.. |ruff| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
    :target: https://github.com/astral-sh/ruff
    :alt: Ruff

.. |ty| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json
    :target: https://github.com/astral-sh/ty
    :alt: Ty

.. |uv| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json
    :target: https://github.com/astral-sh/uv
    :alt: uv

.. |codecov| image:: https://codecov.io/github/sdiebolt/cortexlab-fusi-utils/graph/badge.svg?token=2AXRVOH4OU 
    :target: https://codecov.io/github/sdiebolt/cortexlab-fusi-utils
    :alt: Codecov

Cortexlab Python Utilities for Functional Ultrasound Imaging
============================================================

.. start-about

This repository contains a collection of Python utilities for loading and processing
tasks that are specific to the Cortexlab's functional ultrasound imaging (fUSI) rig.
This includes functions for loading behavioral recordings and synchronizing fUSI data
with behavioral data. Meanwhile, all general-purpose features have been implemented in
the `ConfUSIus <https://github.com/sdiebolt/confusius>`_ package.

Features
--------

- **Load fUSI acquisition times directly from Timeline.mat** - Extract IQ block timing
  without needing intermediate alignment files
- **Load Timeline timestamps** - Access the raw DAQ timestamps for custom synchronization
- **Load wheel velocity data** - Process rotary encoder data and bin it to fUSI frame times

.. stop-about

Quick Start
-----------

.. code-block:: python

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
