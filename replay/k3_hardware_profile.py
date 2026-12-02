"""Reuse the immutable H200 YAML input for Final's K3 Cell startup."""

from contextlib import contextmanager
from pathlib import Path

import yaml


@contextmanager
def cached_h200_profile(upstream):
    from astermind.engine.compute.runtime import HWSpec

    profile = (upstream / "configs/hardware/nvidia_h200.yaml").resolve()
    with profile.open() as source:
        profile_data = yaml.safe_load(source)

    original_init = HWSpec.__init__

    def initialize(specification, source):
        if isinstance(source, (str, Path)) and Path(source).resolve() == profile:
            # HWSpec copies a dict input before constructing the Cell's resources.
            source = profile_data
        original_init(specification, source)

    HWSpec.__init__ = initialize
    try:
        yield
    finally:
        HWSpec.__init__ = original_init
