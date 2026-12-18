"""ArduPilot station-keeping safety interlock tests and wire-level MAVLink UDP tests (including nadir gimbal)."""

from __future__ import annotations

import math
import socket
import time
import pytest
from pymavlink import mavutil

from uav_traffic_monitor.ardupilot_mavlink import (
    TYPEMASK_VEL_AND_YAWRATE,
    ArduPilotTelemetryLink,
    TelemetrySnapshot,
)
from uav_traffic_monitor.config import MavlinkConfig, StationControlConfig
from uav_traffic_monitor.geo_projection import offset_latlon_by_ned
from uav_traffic_monitor.station_controller import TrafficStationController


def _tel(
    mode: str = "GUIDED",
    armed: bool = True,
    lat: float = 28.6139,
    lon: float = 77.2090,
    alt_rel_m: float = 42.0,
    yaw_deg: float = 0.0,
) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        timestamp=100.0,
        connected=True,
        heartbeat_age_s=0.1,
        flight_mode=mode,
        armed=armed,
        lat=lat,
        lon=lon,
        alt_rel_m=alt_rel_m,
        gps_fix_type=3,
        satellites_visible=16,
        yaw_deg=yaw_deg,
    )


def test_station_keeping_safety_interlocks_and_bounded_nudges() -> None:
    cfg = StationControlConfig(
        engage_on_start=False,
        max_horizontal_speed_m_s=1.2,
        max_yaw_rate_deg_s=15.0,
        max_excursion_m=35.0,
    )
    ctrl = TrafficStationController(cfg)
    t0 = _tel(yaw_deg=10.0)

    # 1. OBSERVE_ONLY startup default
    d0 = ctrl.compute_control(t0, now=1.0)
    assert d0.command_active is False
    assert d0.inhibit_reason == "OBSERVE_ONLY"

    # 2. Engage STATION_HOLD & nudge framing forward by +10m, rotate locked road yaw by +25 deg
    ctrl.toggle_station_hold(t0)
    assert ctrl.nudge_framing_body(10.0, 0.0, t0) is True
    ctrl.adjust_locked_heading(25.0)

    # Reject nudge that exceeds 35m geofence leash
    assert ctrl.nudge_framing_body(30.0, 0.0, t0) is False

    d1 = ctrl.compute_control(t0, now=2.0)
    assert d1.command_active is True
    assert d1.should_transmit is True
    assert math.hypot(d1.vx_forward_m_s, d1.vy_right_m_s) <= 1.2001
    assert 0.0 < d1.yaw_rate_deg_s <= 15.0001

    # 3. Pilot switches RC mode to POSHOLD -> auto-disengages STATION_HOLD & transmits immediate hover stop!
    d2 = ctrl.compute_control(_tel(mode="POSHOLD"), now=2.5)
    assert d2.command_active is False
    assert d2.should_transmit is True
    assert d2.vx_forward_m_s == 0.0
    assert d2.yaw_rate_deg_s == 0.0
    assert ctrl.station_hold_enabled is False
    assert "PILOT_OVERRIDE" in d2.inhibit_reason

    # 4. Excursion beyond 35m inhibits commands
    ctrl.toggle_station_hold(t0)
    far_lat, far_lon = offset_latlon_by_ned(t0.lat, t0.lon, 40.0, 0.0)
    d3 = ctrl.compute_control(_tel(lat=far_lat, lon=far_lon), now=3.5)
    assert d3.command_active is False
    assert d3.inhibit_reason == "MAX_EXCURSION_REACHED"


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mavlink_udp_wire_station_velocity_and_nadir_gimbal_commands() -> None:
    port = _free_udp_port()
    link = ArduPilotTelemetryLink(
        MavlinkConfig(connection_string=f"udpin:127.0.0.1:{port}", connect_timeout_s=0.2, mock=False)
    )
    assert link.start() is True

    fcu_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    fcu_sock.bind(("127.0.0.1", 0))
    fcu_sock.settimeout(0.25)
    dest = ("127.0.0.1", port)

    class _Writer:
        def write(self, buf: bytes) -> None:
            fcu_sock.sendto(buf, dest)

    fcu_mav = mavutil.mavlink.MAVLink(_Writer(), srcSystem=1, srcComponent=1)

    try:
        armed_flag = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED | mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        for _ in range(3):
            fcu_mav.heartbeat_send(
                mavutil.mavlink.MAV_TYPE_QUADROTOR,
                mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA,
                armed_flag,
                4,  # GUIDED
                mavutil.mavlink.MAV_STATE_ACTIVE,
            )
            fcu_mav.global_position_int_send(1000, int(28.6139 * 1e7), int(77.2090 * 1e7), 160_000, 42_000, 0, 0, 0, 0)
            time.sleep(0.05)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not link.get_snapshot().is_guided_and_armed:
            time.sleep(0.05)

        assert link.get_snapshot().alt_rel_m == pytest.approx(42.0, abs=0.05)

        # Send station-keep velocity + near-nadir gimbal pitch (-88 deg)
        assert link.send_body_velocity_and_yaw_rate(0.65, -0.30, 5.0) is True
        assert link.send_gimbal_pitch(-88.0) is True

        got_vel = None
        got_mount = None
        rx_deadline = time.monotonic() + 2.0
        while time.monotonic() < rx_deadline and (got_vel is None or got_mount is None):
            try:
                pkt, _ = fcu_sock.recvfrom(2048)
            except socket.timeout:
                continue
            for m in fcu_mav.parse_buffer(pkt) or []:
                if m.get_type() == "SET_POSITION_TARGET_LOCAL_NED":
                    got_vel = m
                elif m.get_type() == "COMMAND_LONG" and m.command == mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL:
                    got_mount = m

        assert got_vel is not None
        assert got_vel.type_mask == TYPEMASK_VEL_AND_YAWRATE
        assert got_vel.vx == pytest.approx(0.65, abs=1e-4)
        assert got_vel.vy == pytest.approx(-0.30, abs=1e-4)

        assert got_mount is not None
        assert got_mount.param1 == pytest.approx(-88.0, abs=1e-4)
    finally:
        link.stop()
        fcu_sock.close()
