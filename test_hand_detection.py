import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest

# main.py imports MediaPipe at module load time. These tests exercise the
# geometry and anti-spam logic without opening a webcam. If MediaPipe is not
# installed in the test environment, provide only the module attributes that
# main.py needs at import time. A real MediaPipe installation is used otherwise.
if importlib.util.find_spec("mediapipe") is None:
    mediapipe_stub = types.ModuleType("mediapipe")
    mediapipe_stub.solutions = SimpleNamespace(
        hands=SimpleNamespace(HAND_CONNECTIONS=None),
        drawing_utils=SimpleNamespace(),
    )
    sys.modules["mediapipe"] = mediapipe_stub

import anti_spam
import main


def make_valid_letter_b_hand():
    """Create 21 synthetic landmarks shaped like the expected B heuristic."""
    points = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]
    points[0] = SimpleNamespace(x=0.0, y=0.0, z=0.0)  # wrist

    finger_indices = [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    ]
    for finger_number, (mcp, pip, dip, tip) in enumerate(finger_indices):
        x = 0.10 + finger_number * 0.10
        points[mcp] = SimpleNamespace(x=x, y=0.20, z=0.0)
        points[pip] = SimpleNamespace(x=x, y=0.40, z=0.0)
        points[dip] = SimpleNamespace(x=x, y=0.60, z=0.0)
        points[tip] = SimpleNamespace(x=x, y=0.80, z=0.0)

    points[4] = SimpleNamespace(x=0.11, y=0.22, z=0.0)
    return points


def test_tc01_valid_letter_b_gesture_is_detected():
    """TC-01: valid B gesture should be accepted by the heuristic."""
    points = make_valid_letter_b_hand()
    assert main.detect_letter_b(points) is True


def test_tc02_bent_finger_is_not_detected_as_letter_b():
    """TC-02: a bent index finger should fail the straight-finger condition."""
    points = make_valid_letter_b_hand()
    points[7] = SimpleNamespace(x=0.35, y=0.50, z=0.0)
    assert main.detect_letter_b(points) is False


def test_tc03_thumb_not_folded_is_not_detected_as_letter_b():
    """TC-03: an extended thumb should fail the folded-thumb condition."""
    points = make_valid_letter_b_hand()
    points[4] = SimpleNamespace(x=0.90, y=0.90, z=0.0)
    assert main.detect_letter_b(points) is False


def test_tc04_anti_spam_triggers_only_after_stable_duration(monkeypatch):
    """TC-04: event must wait for the configured 2-second stability period."""
    clock = {"now": 100.0}
    monkeypatch.setattr(anti_spam.time, "monotonic", lambda: clock["now"])
    gate = anti_spam.CameraAntiSpam(
        stable_seconds=2.0,
        cooldown_seconds=30.0,
        reset_seconds=1.0,
    )

    assert gate.update(True) is False
    clock["now"] = 101.99
    assert gate.update(True) is False
    clock["now"] = 102.0
    assert gate.update(True) is True


def test_tc05_anti_spam_requires_reset_and_respects_cooldown(monkeypatch):
    """TC-05: a new event needs a 1-second reset and 30-second cooldown."""
    clock = {"now": 100.0}
    monkeypatch.setattr(anti_spam.time, "monotonic", lambda: clock["now"])
    gate = anti_spam.CameraAntiSpam(
        stable_seconds=2.0,
        cooldown_seconds=30.0,
        reset_seconds=1.0,
    )

    # First event after 2 seconds.
    assert gate.update(True) is False
    clock["now"] = 102.0
    assert gate.update(True) is True

    # A short disappearance is not enough to reset the active event.
    clock["now"] = 102.1
    assert gate.update(False) is False
    clock["now"] = 103.0
    assert gate.update(False) is False
    assert gate.event_active is True

    # One full second without the gesture resets the active event.
    clock["now"] = 103.1
    assert gate.update(False) is False
    assert gate.event_active is False

    # A new stable gesture is still blocked by the 30-second cooldown.
    clock["now"] = 103.2
    assert gate.update(True) is False
    clock["now"] = 105.2
    assert gate.update(True) is False

    # At 30 seconds after the previous event, it can trigger again.
    clock["now"] = 132.0
    assert gate.update(True) is True
