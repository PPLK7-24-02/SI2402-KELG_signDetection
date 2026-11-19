"""
White-box tests for SAFE SPACE US-19 / cctv_v4.py

Run from the project root:
    python test_cctv_v4_whitebox.py

This tests deterministic V4 logic. It does NOT measure real-world detection
accuracy on a video; real-video accuracy needs manually labelled ground truth.
"""
from __future__ import annotations

import json
import traceback
import unittest
from pathlib import Path

import numpy as np

from cctv_v4 import (
    GestureState,
    PersonTracker,
    gesture_b_score,
    plausible_landmarks,
    raised_wrist,
    update_state,
)

REPORT_PATH = Path("hasil_whitebox_v4.json")

CASE_IDS = {
    "test_001_synthetic_b_geometry": "TC-001",
    "test_002_non_b_geometry_rejected": "TC-002",
    "test_003_invalid_landmarks_rejected": "TC-003",
    "test_004_raised_wrist_accepted": "TC-004",
    "test_005_low_wrist_rejected": "TC-005",
    "test_006_short_burst_does_not_trigger": "TC-006",
    "test_007_sustained_b_evidence_triggers": "TC-007",
    "test_008_continuous_gesture_does_not_spam": "TC-008",
    "test_009_release_resets_active_latch": "TC-009",
    "test_010_cooldown_blocks_repeat_event": "TC-010",
    "test_011_new_event_allowed_after_release_and_cooldown": "TC-011",
    "test_012_person_tracker_keeps_id_for_same_person": "TC-012",
    "test_013_stale_person_track_is_removed": "TC-013",
}


def synthetic_b_landmarks() -> np.ndarray:
    """Construct idealized, orientation-independent four-finger B-like points."""
    p = np.zeros((21, 2), dtype=float)
    coords = {
        0: [100, 200],
        1: [85, 180], 2: [78, 160], 3: [80, 145], 4: [90, 140],
        5: [80, 140], 6: [78, 100], 7: [77, 60], 8: [76, 20],
        9: [95, 135], 10: [94, 95], 11: [93, 55], 12: [92, 15],
        13: [110, 136], 14: [110, 96], 15: [109, 56], 16: [108, 16],
        17: [125, 142], 18: [126, 102], 19: [127, 62], 20: [128, 22],
    }
    for index, point in coords.items():
        p[index] = point
    return p


class SafeSpaceV4WhiteBoxTests(unittest.TestCase):
    def test_001_synthetic_b_geometry(self):
        points = synthetic_b_landmarks()
        score = gesture_b_score(points)
        self.assertGreaterEqual(score, 0.77, f"Expected B-like score >= 0.77, got {score}")

    def test_002_non_b_geometry_rejected(self):
        points = synthetic_b_landmarks()
        # Fold one finger back so the four-finger straightness condition fails.
        points[8] = [100, 145]
        score = gesture_b_score(points)
        self.assertEqual(score, 0.0, f"Expected non-B geometry to score 0, got {score}")

    def test_003_invalid_landmarks_rejected(self):
        points = synthetic_b_landmarks()
        points[8, 0] = np.nan
        self.assertEqual(gesture_b_score(points), 0.0)

        valid_points = synthetic_b_landmarks()
        outside_roi = plausible_landmarks(
            valid_points,
            roi=(0, 0, 300, 300),
            wrist=np.array([100, 200], dtype=float),
            radius=150,
            min_px=22,
        )
        self.assertTrue(outside_roi)

        invalid_points = valid_points.copy()
        invalid_points[8] = [500, 500]
        self.assertFalse(
            plausible_landmarks(
                invalid_points,
                roi=(0, 0, 300, 300),
                wrist=np.array([100, 200], dtype=float),
                radius=150,
                min_px=22,
            )
        )

    def test_004_raised_wrist_accepted(self):
        keypoints = np.zeros((17, 3), dtype=float)
        keypoints[5] = [80, 100, 0.95]   # left shoulder
        keypoints[9] = [80, 70, 0.95]    # left wrist above shoulder
        self.assertTrue(
            raised_wrist(keypoints, "L", bbox=(0, 0, 200, 300), tolerance=0.16)
        )

    def test_005_low_wrist_rejected(self):
        keypoints = np.zeros((17, 3), dtype=float)
        keypoints[5] = [80, 100, 0.95]
        keypoints[9] = [80, 190, 0.95]
        self.assertFalse(
            raised_wrist(keypoints, "L", bbox=(0, 0, 200, 300), tolerance=0.16)
        )

    def test_006_short_burst_does_not_trigger(self):
        state = GestureState()
        fired = [
            update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3)
            for t in (0.0, 0.2, 0.4)
        ]
        self.assertFalse(any(fired), "A short burst must not create an event")

    def test_007_sustained_b_evidence_triggers(self):
        state = GestureState()
        fired_at = []
        for t in (0.0, 0.3, 0.6, 0.9):
            if update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3):
                fired_at.append(t)
        self.assertEqual(fired_at, [0.9], f"Expected one event at 0.9s, got {fired_at}")

    def test_008_continuous_gesture_does_not_spam(self):
        state = GestureState()
        first = False
        for t in (0.0, 0.3, 0.6, 0.9):
            first = update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3) or first
        self.assertTrue(first, "Precondition: first sustained gesture should trigger")

        repeat_events = []
        for t in (1.0, 1.3, 1.6, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0):
            if update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3):
                repeat_events.append(t)
        self.assertEqual(repeat_events, [], f"Continuous gesture caused repeat events: {repeat_events}")

    def test_009_release_resets_active_latch(self):
        state = GestureState()
        for t in (0.0, 0.3, 0.6, 0.9):
            update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3)
        self.assertTrue(state.active)

        update_state(state, 1.5, False, 0.85, 0.85, 0.55, 5.0, min_hits=3)
        self.assertFalse(state.active, "Latch should reset after >= 0.55s without positive B evidence")

    def test_010_cooldown_blocks_repeat_event(self):
        state = GestureState()
        for t in (0.0, 0.3, 0.6, 0.9):
            update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3)

        # Release resets the active latch, but the 5-second cooldown is still active.
        update_state(state, 1.5, False, 0.85, 0.85, 0.55, 5.0, min_hits=3)
        fired = []
        for t in (2.0, 2.3, 2.6, 2.9):
            if update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3):
                fired.append(t)
        self.assertEqual(fired, [], f"Cooldown failed; repeat event at {fired}")

    def test_011_new_event_allowed_after_release_and_cooldown(self):
        state = GestureState()
        for t in (0.0, 0.3, 0.6, 0.9):
            update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3)

        update_state(state, 1.5, False, 0.85, 0.85, 0.55, 5.0, min_hits=3)
        fired = []
        for t in (6.0, 6.3, 6.6, 6.9):
            if update_state(state, t, True, 0.85, 0.85, 0.55, 5.0, min_hits=3):
                fired.append(t)
        self.assertEqual(fired, [6.9], f"Expected a new event after release/cooldown, got {fired}")

    def test_012_person_tracker_keeps_id_for_same_person(self):
        tracker = PersonTracker(max_age=3)
        keypoints = np.zeros((17, 3), dtype=float)
        tracker.update([(np.array([10, 10, 100, 150]), keypoints)], frame_no=0)
        first_ids = list(tracker.tracks.keys())
        tracker.update([(np.array([12, 12, 102, 152]), keypoints)], frame_no=1)
        second_ids = list(tracker.tracks.keys())
        self.assertEqual(first_ids, [1])
        self.assertEqual(second_ids, first_ids, "Same overlapping person should retain its track ID")

    def test_013_stale_person_track_is_removed(self):
        tracker = PersonTracker(max_age=2)
        keypoints = np.zeros((17, 3), dtype=float)
        tracker.update([(np.array([10, 10, 100, 150]), keypoints)], frame_no=0)
        tracker.update([], frame_no=5)
        self.assertEqual(tracker.tracks, {}, "Stale track should be deleted after max_age")


class ReportingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.case_rows = []

    def _record(self, test, status, detail=""):
        method = getattr(test, "_testMethodName", "")
        case_id = CASE_IDS.get(method, method)
        row = {
            "case_id": case_id,
            "test_name": method,
            "status": status,
            "detail": detail,
        }
        self.case_rows.append(row)
        print(f"[{status}] {case_id} | {method}" + (f" | {detail}" if detail else ""))

    def addSuccess(self, test):
        super().addSuccess(test)
        self._record(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._record(test, "FAIL", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self._record(test, "ERROR", self._exc_info_to_string(err, test))


class ReportingRunner(unittest.TextTestRunner):
    resultclass = ReportingResult


def main():
    print("=" * 68)
    print("SAFE SPACE US-19 | WHITE-BOX TEST V4")
    print("=" * 68)
    print("[INFO] Menguji fungsi asli dari cctv_v4.py; tidak menjalankan kamera/video.")
    print("[INFO] Parameter temporal mengikuti pemanggilan live runner: min_hits=3.")
    print("[INFO] Uji B memakai landmark sintetis; bukan bukti akurasi pada video nyata.")
    print("-" * 68)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SafeSpaceV4WhiteBoxTests)
    runner = ReportingRunner(verbosity=0)
    result = runner.run(suite)

    passed = sum(row["status"] == "PASS" for row in result.case_rows)
    failed = sum(row["status"] == "FAIL" for row in result.case_rows)
    errors = sum(row["status"] == "ERROR" for row in result.case_rows)
    total = result.testsRun
    status = "PASS" if result.wasSuccessful() else "FAIL"

    report = {
        "title": "SAFE SPACE US-19 V4 White-box Test",
        "overall_status": status,
        "total_test_cases": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "cases": result.case_rows,
        "scope": [
            "Synthetic B-like landmark geometry",
            "Non-B geometry rejection",
            "Landmark plausibility",
            "Raised-wrist gate",
            "Temporal hold and minimum evidence",
            "Anti-spam active latch",
            "Release reset",
            "Cooldown",
            "Person tracking identity and expiry",
        ],
        "limitations": [
            "A PASS on synthetic B landmarks does not prove real-world SIBI B classification accuracy.",
            "Real-video accuracy requires independently labelled B and non-B samples.",
            "The algorithm describes POTENTIAL_SIBI_B_REVIEW candidates, not confirmed emergencies.",
        ],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 68)
    print(f"TOTAL TEST CASE : {total}")
    print(f"PASS            : {passed}")
    print(f"FAIL            : {failed}")
    print(f"ERROR           : {errors}")
    print(f"STATUS          : {status}")
    print(f"[REPORT] {REPORT_PATH.resolve()}")
    print("=" * 68)

    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
