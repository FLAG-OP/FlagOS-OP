"""Operator-local logical-device override without editing shared profiles."""
from __future__ import annotations

import os
from dataclasses import replace

from common.device import load_profile as _load_common_profile

# wt-2027-01-02-fix
# wt <liyanze1560495@hotmail.com>


def load_profile(name: str = "p800-kunlunxin-gems5"):
    profile = _load_common_profile(name)
    device = os.environ.get("SIGMOID_TEST_DEVICE")
    if device:
        # CUDA_VISIBLE_DEVICES is a physical list; device is the logical ordinal.
        profile = replace(profile, torch_device=device,
                          visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES",
                                                         profile.visible_devices))
    return profile
