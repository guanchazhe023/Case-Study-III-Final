"""Capacity and display values for the legacy scenario format."""

import json
from pathlib import Path


_PROFILES = json.loads(Path(__file__).with_name("hardware_profiles.json").read_text(encoding="utf-8"))
KV_HBM_UTILIZATION_PERCENT = 90
KV_RUNTIME_RESERVE_BYTES = 2 * 2**30


def fast_hbm_capacity_bytes(hardware_id):
    return _PROFILES[hardware_id]["hbm_capacity_gib"] * 2**30


def nominal_peaks(hardware_id):
    p = _PROFILES[hardware_id]
    return dict(bf16_tflops=p["bf16_flops"]/1e12, hbm_tb_s=p["hbm_bytes_per_s"]/1e12)
