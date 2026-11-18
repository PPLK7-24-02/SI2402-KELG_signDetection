import numpy as np
import pytest
import cctv_v4 as sut


def make_valid_b_hand(offset=(100.0, 100.0)):
    ox, oy = offset
    p = np.zeros((21, 2), dtype=float)
    p[0] = [ox, oy]
    fingers = (
        (5, 6, 7, 8, -15.0),
        (9, 10, 11, 12, -5.0),
        (13, 14, 15, 16, 5.0),
        (17, 18, 19, 20, 15.0),
    )
    for mcp, pip, dip, tip, dx in fingers:
        x = ox + dx
        p[mcp] = [x, oy + 40]
        p[pip] = [x, oy + 55]
        p[dip] = [x, oy + 70]
        p[tip] = [x, oy + 85]
    p[1] = [ox + 2, oy + 8]
    p[2] = [ox + 3, oy + 16]
    p[3] = [ox + 1, oy + 23]
    p[4] = [ox, oy + 30]
    return p


def make_pose_keypoints():
    kps = np.zeros((17, 3), dtype=float)
    kps[5] = [80.0, 100.0, 0.95]
    kps[6] = [120.0, 100.0, 0.95]
    kps[9] = [80.0, 75.0, 0.95]
    kps[10] = [120.0, 75.0, 0.95]
    return kps


def test_tc01_valid_b_geometry_returns_positive_score():
    score = sut.gesture_b_score(make_valid_b_hand())
    assert 0.72 <= score <= 0.99


# TC-02: invalid geometry branches
@pytest.mark.parametrize(
    "mutation",
    ["bent_finger", "open_thumb", "wrong_shape", "nan_coordinate"],
    ids=["jari_ditekuk", "ibu_jari_terbuka", "jumlah_landmark_salah", "koordinat_nan"],
)
def test_tc02_invalid_b_geometry_is_rejected(mutation):
    points = make_valid_b_hand()
    if mutation == "bent_finger":
        points[8] = [85.0, 130.0]
    elif mutation == "open_thumb":
        points[4] = [180.0, 100.0]
    elif mutation == "wrong_shape":
        points = points[:20]
    elif mutation == "nan_coordinate":
        points[8, 0] = np.nan
    assert sut.gesture_b_score(points) == 0.0


# TC-03: landmark plausibility and raised-wrist gate
def test_tc03_landmark_and_raised_wrist_validation():
    points = make_valid_b_hand()
    roi = (0, 0, 300, 300)
    wrist = points[0].copy()
    assert sut.plausible_landmarks(points, roi, wrist, radius=100.0, min_px=22)

    outside = points.copy()
    outside[8] = [400.0, 180.0]
    assert not sut.plausible_landmarks(outside, roi, wrist, radius=100.0, min_px=22)

    kps = make_pose_keypoints()
    bbox = np.array([0.0, 0.0, 200.0, 300.0])
    assert sut.raised_wrist(kps, "L", bbox)

    lowered = kps.copy()
    lowered[9, 1] = 180.0
    assert not sut.raised_wrist(lowered, "L", bbox)

    low_conf = kps.copy()
    low_conf[9, 2] = 0.10
    assert not sut.raised_wrist(low_conf, "L", bbox)


# TC-04: tracking continuity and expiration
def test_tc04_tracker_keeps_id_and_expires_old_track():
    tracker = sut.PersonTracker(max_age=2)
    box = np.array([10.0, 10.0, 110.0, 210.0])
    kps = make_pose_keypoints()

    tracker.update([(box, kps)], frame_no=0)
    assert len(tracker.tracks) == 1
    first_id = next(iter(tracker.tracks))

    tracker.update([(box.copy(), kps.copy())], frame_no=1)
    assert len(tracker.tracks) == 1
    assert next(iter(tracker.tracks)) == first_id

    tracker.update([], frame_no=4)
    assert len(tracker.tracks) == 0


# TC-05: temporal hold, release, cooldown, anti-spam
def test_tc05_temporal_filter_requires_hold_and_respects_cooldown():
    state = sut.GestureState()
    settings = dict(
        window_seconds=0.85, min_ratio=0.85, release_seconds=0.55,
        cooldown=5.0, min_hits=3,
    )

    assert not sut.update_state(state, 0.00, True, **settings)
    assert not sut.update_state(state, 0.30, True, **settings)
    assert not sut.update_state(state, 0.60, True, **settings)
    assert sut.update_state(state, 0.85, True, **settings)

    # Active latch prevents a duplicate event.
    assert not sut.update_state(state, 1.00, False, **settings)

    # Continuous absence reaches release_seconds and resets the latch.
    assert not sut.update_state(state, 1.41, False, **settings)
    assert state.active is False

    # New evidence must span the hold window and satisfy cooldown.
    assert not sut.update_state(state, 5.00, True, **settings)
    assert not sut.update_state(state, 5.30, True, **settings)
    assert not sut.update_state(state, 5.60, True, **settings)
    assert sut.update_state(state, 5.85, True, **settings)
