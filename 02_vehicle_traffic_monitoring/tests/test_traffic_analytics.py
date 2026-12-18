"""Unit tests for line-crossing deduplication, polygonal queue/congestion metrics, turning movements & clustering."""

from __future__ import annotations

import pytest

from uav_traffic_monitor.ardupilot_mavlink import TelemetrySnapshot
from uav_traffic_monitor.config import AnalyticsConfig, CameraGeometryConfig, CountingLineSpec, RoadPolygonSpec
from uav_traffic_monitor.geo_projection import AerialGeoProjector
from uav_traffic_monitor.traffic_analytics import TrafficAnalyticsEngine, segments_intersect_directed
from uav_traffic_monitor.vehicle_tracker import CompletedTrajectory, TrackedVehicle


def _veh(
    tid: int,
    cat: str,
    prev_xy: tuple[float, float],
    curr_xy: tuple[float, float],
    speed_kmh: float = 36.0,
    box_wh: tuple[float, float] = (80.0, 45.0),
    age: int = 5,
) -> TrackedVehicle:
    cx, cy = curr_xy
    w, h = box_wh
    return TrackedVehicle(
        track_id=tid,
        category=cat,
        raw_class_name=cat,
        confidence=0.88,
        bbox_xyxy=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
        center_px=curr_xy,
        prev_center_px=prev_xy,
        velocity_px_s=(curr_xy[0] - prev_xy[0], curr_xy[1] - prev_xy[1]),
        speed_kmh=speed_kmh,
        heading_img_deg=0.0,
        age_frames=age,
        dwell_time_s=1.0,
        is_queued=speed_kmh <= 5.5,
    )


def test_directed_line_crossing_and_strict_duplicate_prevention() -> None:
    assert segments_intersect_directed((100, 200), (100, 300), (50, 250), (150, 250)) == "FORWARD"
    assert segments_intersect_directed((100, 300), (100, 200), (50, 250), (150, 250)) == "REVERSE"
    assert segments_intersect_directed((10, 200), (10, 300), (50, 250), (150, 250)) is None

    ana_cfg = AnalyticsConfig(
        counting_lines=[CountingLineSpec("Gate_A", [0.2, 0.5], [0.8, 0.5])],
        road_polygons=[RoadPolygonSpec("Zone_1", [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]])],
    )
    engine = TrafficAnalyticsEngine(ana_cfg, min_track_age_for_count=2)
    proj = AerialGeoProjector(CameraGeometryConfig())
    tel = TelemetrySnapshot(connected=True, lat=28.6139, lon=77.2090, alt_rel_m=40.0, gps_fix_type=3)

    # Frame 1: Car #10 crosses Gate_A (y=360 on 720p) downward
    v1 = _veh(10, "car", (640.0, 340.0), (640.0, 380.0))
    lines, _, _, _ = engine.update([v1], [], 1280, 720, 0.05, proj, tel, timestamp=100.0)
    assert lines[0].total_count == 1
    assert lines[0].forward_count == 1
    assert len(engine.crossing_events) == 1
    assert engine.crossing_events[0].lat is not None

    # Frame 2: Same Car #10 jitters back & forth across Gate_A -> MUST NOT double count!
    v1_jitter = _veh(10, "car", (640.0, 380.0), (640.0, 345.0))
    lines, _, _, _ = engine.update([v1_jitter], [], 1280, 720, 0.05, proj, tel, timestamp=100.1)
    assert lines[0].total_count == 1
    assert engine.unique_line_crossed_counts_by_class()["car"] == 1


def test_polygonal_queue_length_and_congestion_escalation() -> None:
    ana_cfg = AnalyticsConfig(
        counting_lines=[],
        road_polygons=[RoadPolygonSpec("Approach", [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])],
    )
    engine = TrafficAnalyticsEngine(ana_cfg)
    proj = AerialGeoProjector(CameraGeometryConfig())
    tel = TelemetrySnapshot(connected=True, lat=28.6, lon=77.2, alt_rel_m=40.0, gps_fix_type=3)
    gsd = 0.05  # 5 cm/px

    # 3 stopped vehicles lined up 200 px (10 m) apart -> HEAVY congestion & physical queue length > 10m
    q_vehs = [
        _veh(1, "car", (400, 360), (400, 360), speed_kmh=0.5),
        _veh(2, "bus", (500, 360), (500, 360), speed_kmh=1.2, box_wh=(120, 55)),
        _veh(3, "truck", (600, 360), (600, 360), speed_kmh=0.0, box_wh=(110, 55)),
    ]
    _, zones, overall, _ = engine.update(q_vehs, [], 1280, 720, gsd, proj, tel, timestamp=200.0)
    assert len(zones) == 1
    assert zones[0].queued_count == 3
    assert zones[0].queue_length_m == pytest.approx((200.0 + 103.333) * 0.05, rel=0.05)
    assert zones[0].congestion_level in ("HEAVY", "GRIDLOCK")
    assert overall in ("HEAVY", "GRIDLOCK")


def test_turning_movements_and_trajectory_clustering() -> None:
    ana_cfg = AnalyticsConfig(max_trajectory_clusters=3)
    engine = TrafficAnalyticsEngine(ana_cfg)

    # 1. West -> East STRAIGHT
    t_straight_1 = CompletedTrajectory(
        track_id=1,
        category="car",
        first_ts=0.0,
        last_ts=4.0,
        points_norm=[(0.05 + 0.1 * i, 0.58) for i in range(10)],
        avg_speed_kmh=42.0,
    )
    t_straight_2 = CompletedTrajectory(
        track_id=2,
        category="truck",
        first_ts=1.0,
        last_ts=5.0,
        points_norm=[(0.05 + 0.1 * i, 0.59) for i in range(10)],
        avg_speed_kmh=38.0,
    )
    # 2. West -> South RIGHT TURN (+X East then +Y South = clockwise in image = driver's right turn)
    t_right = CompletedTrajectory(
        track_id=3,
        category="car",
        first_ts=0.0,
        last_ts=5.0,
        points_norm=[(0.10, 0.60), (0.25, 0.60), (0.40, 0.60), (0.44, 0.65), (0.44, 0.78), (0.44, 0.92)],
        avg_speed_kmh=26.0,
    )
    # 3. North -> East LEFT TURN (+Y Southbound then +X Eastbound = counter-clockwise = driver's left turn)
    t_left = CompletedTrajectory(
        track_id=4,
        category="bus",
        first_ts=0.0,
        last_ts=6.0,
        points_norm=[(0.43, 0.08), (0.43, 0.25), (0.43, 0.45), (0.48, 0.56), (0.68, 0.56), (0.90, 0.56)],
        avg_speed_kmh=24.0,
    )

    engine.ingest_final_trajectories([t_straight_1, t_straight_2, t_right, t_left])
    summary = engine.turning_summary_counts()
    assert summary["STRAIGHT"] == 2
    assert summary["RIGHT_TURN"] == 1
    assert summary["LEFT_TURN"] == 1

    clusters = engine.cluster_trajectories()
    assert len(clusters) == 3
    assert clusters[0].member_count == 2
    assert clusters[0].dominant_movement == "STRAIGHT"
