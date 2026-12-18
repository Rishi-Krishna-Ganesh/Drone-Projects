"""Unit tests for 3D camera-to-ground GPS projection, Kalman motion filtering, Re-ID, and DeepSORT association."""

from __future__ import annotations

import math
import numpy as np
import pytest

from uav_human_tracker.ardupilot_mavlink import TelemetrySnapshot
from uav_human_tracker.config import CameraGeometryConfig
from uav_human_tracker.geo_estimator import GroundGeoEstimator, ned_distance_between_latlon
from uav_human_tracker.kalman_reid import (
    DeepSortKalmanTracker,
    ImageTargetKalmanFilter,
    RawDetection,
    compute_appearance_embedding,
    cosine_similarity,
)


def test_nadir_ground_projection_directly_below_uav() -> None:
    cfg = CameraGeometryConfig(hfov_deg=78.0, vfov_deg=47.0, gimbal_pitch_deg=-90.0, stabilized_gimbal=True)
    est = GroundGeoEstimator(cfg)
    tel = TelemetrySnapshot(
        connected=True,
        lat=28.6139,
        lon=77.2090,
        alt_rel_m=20.0,
        gps_fix_type=3,
        yaw_deg=45.0,
    )
    res = est.estimate_target_ground_position((640.0, 360.0), 1280, 720, tel)
    assert res.valid is True
    assert res.slant_range_m == pytest.approx(20.0, abs=1e-3)
    assert res.horizontal_distance_m == pytest.approx(0.0, abs=1e-3)
    assert res.target_lat == pytest.approx(28.6139, abs=1e-6)
    assert res.target_lon == pytest.approx(77.2090, abs=1e-6)


def test_oblique_ground_projection_geometry_and_gps() -> None:
    cfg = CameraGeometryConfig(hfov_deg=78.0, vfov_deg=47.0, gimbal_pitch_deg=-35.0, stabilized_gimbal=True)
    est = GroundGeoEstimator(cfg)

    # Facing due North (yaw=0), center pixel should project due North at h / tan(35 deg)
    tel_north = TelemetrySnapshot(
        connected=True,
        lat=28.6139,
        lon=77.2090,
        alt_rel_m=18.0,
        gps_fix_type=3,
        yaw_deg=0.0,
    )
    res_n = est.estimate_target_ground_position((640.0, 360.0), 1280, 720, tel_north)
    expected_horiz = 18.0 / math.tan(math.radians(35.0))
    expected_slant = 18.0 / math.sin(math.radians(35.0))

    assert res_n.valid is True
    assert res_n.north_offset_m == pytest.approx(expected_horiz, rel=1e-3)
    assert res_n.east_offset_m == pytest.approx(0.0, abs=1e-3)
    assert res_n.slant_range_m == pytest.approx(expected_slant, rel=1e-3)
    assert res_n.target_lat is not None and res_n.target_lon is not None

    dn, de, dist = ned_distance_between_latlon(tel_north.lat, tel_north.lon, res_n.target_lat, res_n.target_lon)
    assert dn == pytest.approx(expected_horiz, abs=0.05)
    assert de == pytest.approx(0.0, abs=0.05)
    assert dist == pytest.approx(expected_horiz, abs=0.05)

    # Facing due East (yaw=90), target to the right of image center -> East > 0 and South (North < 0)
    tel_east = TelemetrySnapshot(
        connected=True,
        lat=28.6139,
        lon=77.2090,
        alt_rel_m=18.0,
        gps_fix_type=3,
        yaw_deg=90.0,
    )
    res_e = est.estimate_target_ground_position((900.0, 360.0), 1280, 720, tel_east)
    assert res_e.valid is True
    assert res_e.east_offset_m > 20.0
    assert res_e.north_offset_m < -3.0


def test_skyward_ray_rejected_gracefully() -> None:
    cfg = CameraGeometryConfig(hfov_deg=78.0, vfov_deg=60.0, gimbal_pitch_deg=-5.0, stabilized_gimbal=True)
    est = GroundGeoEstimator(cfg)
    tel = TelemetrySnapshot(connected=True, lat=28.6, lon=77.2, alt_rel_m=15.0, gps_fix_type=3)
    # Top of image looks +25 deg above optical axis (-5 + 25 = +20 deg above horizon)
    res = est.estimate_target_ground_position((640.0, 10.0), 1280, 720, tel)
    assert res.valid is False


def test_kalman_filter_estimates_image_velocity() -> None:
    kf = ImageTargetKalmanFilter((100.0, 200.0, 140.0, 300.0))
    dt = 0.05
    # Move box horizontally at +120 px/s and vertically at -40 px/s for 1.5 seconds
    for step in range(1, 31):
        kf.predict(dt)
        dx = 120.0 * step * dt
        dy = -40.0 * step * dt
        kf.update((100.0 + dx, 200.0 + dy, 140.0 + dx, 300.0 + dy))

    vx, vy = kf.velocity_px_s
    assert vx == pytest.approx(120.0, rel=0.12)
    assert vy == pytest.approx(-40.0, rel=0.15)


def test_appearance_reid_and_deepsort_persistence() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Person A: red top, blue bottom
    frame[100:150, 100:140] = (20, 30, 220)
    frame[150:200, 100:140] = (200, 50, 20)
    # Person B: green top, gray bottom
    frame[100:150, 300:340] = (30, 210, 40)
    frame[150:200, 300:340] = (90, 90, 90)

    emb_a1 = compute_appearance_embedding(frame, (100, 100, 140, 200))
    emb_a2 = compute_appearance_embedding(frame, (101, 101, 139, 199))
    emb_b = compute_appearance_embedding(frame, (300, 100, 340, 200))

    assert cosine_similarity(emb_a1, emb_a2) > 0.95
    assert cosine_similarity(emb_a1, emb_b) < 0.55

    tracker = DeepSortKalmanTracker(min_hits=2)
    ids_per_step = []
    for k in range(8):
        ts = 1000.0 + k * 0.1
        d1 = RawDetection((100 + k * 6, 100, 140 + k * 6, 200), 0.9, 0, "person", emb_a1)
        d2 = RawDetection((300 - k * 5, 100, 340 - k * 5, 200), 0.88, 0, "person", emb_b)
        out = tracker.update([d1, d2], (480, 640), ts)
        ids_per_step.append([t.track_id for t in out])

    assert ids_per_step[0] == [1, 2]
    assert ids_per_step[-1] == [1, 2]
