"""Check that config.py and the simulator agree on shared settings."""
import os
import sys

import pytest

# Make the repo root importable no matter where pytest is started from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config
from src.data import simulator

# Settings that must have the same value in config.py and simulator.py.
SHARED_NAMES = ["DT", "ORBIT_STEPS", "ECLIPSE_FRAC", "PASS_START", "PASS_LEN"]


@pytest.mark.parametrize("name", SHARED_NAMES)
def test_shared_constant_matches(name):
    """Each shared constant has the same value in config and in the simulator."""
    assert getattr(config, name) == getattr(simulator, name)


def test_event_kinds_cover_all_non_normal_classes():
    """Every non-normal class is produced by at least one simulator event kind."""
    produced = {simulator.EVENTS[k][0] for k in simulator.EVENTS}
    expected = set(config.CLASSES) - {"normal"}
    assert produced == expected
