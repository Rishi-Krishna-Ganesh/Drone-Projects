"""Safety supervisor interlock tests and wire-level ArduPilot MAVLink UDP loopback tests."""

from __future__ import annotations

import math
import socket
import time
import numpy as np
import pytest
from pymavlink import mavutil

from uav_human_tracker.alerts import AlertManager
from uav_human_tracker.ardupilot_mavlink import (
    TYPEMASK_VEL_AND_YAWRATE,
    ArduPilotTelemetryLink,
    TelemetrySnapshot,
)
from uav_human_tracker.config import ControlConfig, DetectorConfig, MavlinkConfig, TrackerConfig
from uav_human_tracker.controller import TargetLockAndSafetyController
from uav_human_tracker.detector_tracker import HumanDetectorTracker
from uav_human_tracker.geo_estimator import GroundEstimate, offset_latlon_by_ned
from uav_human_tracker.kalman_reid import TrackedPerson


def _make_person(
    tid: int = 1,
    err_x: float = 0.45,
    err_y: float = 0.0,
    is_coasting: bool = False,
    emb: np.ndarray | None = None,
) -> TrackedPerson:
    return TrackedPerson(
        track_id=tid,
        bbox_xyxy=(800.0, 300.0, 860.0, 440.0),
        smoothed_bbox_xyxy=(800.0, 300.0, 860.0, 440.0),
        confidence=0.91,
        center_px=(830.0, 370.0),
        bottom_center_px=(830.0, 440.0),
        velocity_px_s=(15.0, 0.0),
        norm_error_xy=(err_x, err_y),
        norm_velocity_xy=(0.02, 0.0),
        is_coasting=is_coasting,
        embedding=emb,
    )


def _guided_telemetry(
    mode: str = "GUIDED",
    armed: bool = True,
    alt_rel_m: float = 18.0,
    lat: float = 28.6139,
    lon: float = 77.2090,
    connected: bool = True,
) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        timestamp=100.0,
        connected=connected,
        heartbeat_age_s=0.1 if connected else 10.0,
        flight_mode=mode,
        armed=armed,
        lat=lat,
        lon=lon,
        alt_rel_m=alt_rel_m,
        gps_fix_type=3,
        satellites_visible=15,
    )


def test_safety_interlocks_and_bounded_saturation() -> None:
    cfg = ControlConfig(
        mode="yaw_and_position",
        engage_on_start=False,
        max_yaw_rate_deg_s=20.0,
        max_forward_speed_m_s=1.5,
        max_lateral_speed_m_s=1.0,
        max_accel_m_s2=100.0,  # High slew in unit test to test steady-state hard clamp immediately
        max_yaw_accel_deg_s2=500.0,
        max_excursion_m=50.0,
    )
    alerts = AlertManager()
    ctrl = TargetLockAndSafetyController(cfg, alerts)
    target = _make_person(err_x=0.95)
    geo_far = GroundEstimate(valid=True, horizontal_distance_m=45.0, slant_range_m=48.0)
    tel = _guided_telemetry()

    # 1. Default startup is strictly OBSERVE_ONLY
    d0 = ctrl.compute_control(target, geo_far, 720, tel, now=10.0)
    assert d0.command_active is False
    assert d0.inhibit_reason == "OBSERVE_ONLY"

    # 2. Engage FOLLOW -> bounded yaw & forward speed strictly within safety limits
    ctrl.toggle_follow(tel, now=10.1)
    d1 = ctrl.compute_control(target, geo_far, 720, tel, now=10.3)
    assert d1.command_active is True
    assert d1.should_transmit is True
    assert 0.0 < d1.yaw_rate_deg_s <= 20.0
    assert 0.0 < d1.vx_forward_m_s <= 1.5
    assert abs(d1.vy_right_m_s) <= 1.0

    # 3. Pilot flips RC mode switch to LOITER -> immediately auto-disengages FOLLOW and sends 0-vel stop!
    tel_loiter = _guided_telemetry(mode="LOITER")
    d2 = ctrl.compute_control(target, geo_far, 720, tel_loiter, now=10.5)
    assert d2.command_active is False
    assert d2.should_transmit is True  # Immediate zero-velocity stop packet
    assert d2.vx_forward_m_s == 0.0
    assert d2.yaw_rate_deg_s == 0.0
    assert ctrl.follow_enabled is False
    assert "PILOT_OVERRIDE" in d2.inhibit_reason

    # 4. Re-engage and test Geofence excursion leash (>50 m from engagement point)
    ctrl.toggle_follow(tel, now=11.0)
    far_lat, far_lon = offset_latlon_by_ned(tel.lat, tel.lon, 60.0, 0.0)
    tel_excursed = _guided_telemetry(lat=far_lat, lon=far_lon)
    d3 = ctrl.compute_control(target, geo_far, 720, tel_excursed, now=11.2)
    assert d3.command_active is False
    assert d3.inhibit_reason == "MAX_EXCURSION_REACHED"


def test_reid_target_reacquisition_after_occlusion() -> None:
    cfg = ControlConfig()
    alerts = AlertManager()
    ctrl = TargetLockAndSafetyController(cfg, alerts)
    dt = HumanDetectorTracker(DetectorConfig(), TrackerConfig(reid_similarity_thres=0.75))

    emb = np.ones(64, dtype=np.float32)
    emb /= float(np.linalg.norm(emb))

    p_initial = _make_person(tid=4, emb=emb)
    ctrl.select_target_by_id(4, [p_initial], now=1.0)
    resolved1 = ctrl.resolve_locked_target([p_initial], dt, (720, 1280), now=1.0)
    assert resolved1 is not None and resolved1.track_id == 4

    # 1.2s later ID #4 disappears and re-appears nearby as ID #19 with matching appearance
    p_reappeared = _make_person(tid=19, emb=emb)
    resolved2 = ctrl.resolve_locked_target([p_reappeared], dt, (720, 1280), now=2.2)
    assert resolved2 is not None
    assert resolved2.track_id == 19
    assert ctrl.locked_id == 19


def _find_free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_real_pymavlink_udp_telemetry_and_guided_command_wire_format() -> None:
    """Verify wire-level MAVLink2 communication against a simulated ArduPilot Copter UDP endpoint."""
    port = _find_free_udp_port()

    # ArduPilotTelemetryLink listens on udpin:127.0.0.1:<port>
    mav_cfg = MavlinkConfig(
        connection_string=f"udpin:127.0.0.1:{port}",
        connect_timeout_s=0.2,
        telemetry_rate_hz=5,
        mock=False,
    )
    link = ArduPilotTelemetryLink(mav_cfg)
    assert link.start() is True

    # Simulated ArduPilot FCU uses its own ephemeral UDP port sending to 127.0.0.1:<port>
    # (avoids pymavlink Windows `udpout` binding to the exact same local port as `udpin`)
    fcu_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    fcu_sock.bind(("127.0.0.1", 0))
    fcu_sock.settimeout(0.25)
    dest = ("127.0.0.1", port)

    class _SockWriter:
        def write(self, buf: bytes) -> None:
            fcu_sock.sendto(buf, dest)

    fcu_mav = mavutil.mavlink.MAVLink(_SockWriter(), srcSystem=1, srcComponent=1)

    try:
        # Send ArduPilot Copter GUIDED (custom_mode=4) + ARMED heartbeat & GPS telemetry
        armed_flag = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED | mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        for _ in range(4):
            fcu_mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_QUADROTOR,
                mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA,
                armed_flag,
                4,  # Copter GUIDED = 4
                mavutil.mavlink.MAV_STATE_ACTIVE,
            )
            fcu_mav.global_position_int_send(
                1000,
                int(28.6139 * 1e7),
                int(77.2090 * 1e7),
                140_000,
                22_500,  # 22.5 m relative altitude
                0,
                0,
                0,
                9000,  # 90.0 deg heading
            )
            fcu_mav.gps_raw_int_send(1000, 3, int(28.6139 * 1e7), int(77.2090 * 1e7), 140_000, 80, 100, 0, 0, 16)
            time.sleep(0.05)

        deadline = time.monotonic() + 2.0
        snap = link.get_snapshot()
        while time.monotonic() < deadline and not snap.is_guided_and_armed:
            time.sleep(0.05)
            snap = link.get_snapshot()

        assert snap.connected is True
        assert snap.armed is True
        assert snap.flight_mode == "GUIDED"
        assert snap.alt_rel_m == pytest.approx(22.5, abs=0.05)
        assert snap.satellites_visible == 16

        # Transmit bounded GUIDED body velocity + yaw rate command and inspect received MAVLink packet
        assert link.send_body_velocity_and_yaw_rate(1.1, -0.25, 14.0) is True

        rx_cmd = None
        rx_deadline = time.monotonic() + 2.0
        while time.monotonic() < rx_deadline and rx_cmd is None:
            try:
                pkt, _ = fcu_sock.recvfrom(2048)
            except socket.timeout:
                continue
            msgs = fcu_mav.parse_buffer(pkt) or []
            for m in msgs:
                if m.get_type() == "SET_POSITION_TARGET_LOCAL_NED":
                    rx_cmd = m
                    break

        assert rx_cmd is not None
        assert rx_cmd.coordinate_frame == mavutil.mavlink.MAV_FRAME_BODY_NED
        assert rx_cmd.type_mask == TYPEMASK_VEL_AND_YAWRATE
        assert rx_cmd.vx == pytest.approx(1.1, abs=1e-4)
        assert rx_cmd.vy == pytest.approx(-0.25, abs=1e-4)
        assert rx_cmd.vz == pytest.approx(0.0, abs=1e-4)
        assert rx_cmd.yaw_rate == pytest.approx(math.radians(14.0), abs=1e-4)
    finally:
        link.stop()
        fcu_sock.close()
