"""ArduPilot Copter MAVLink telemetry link, nadir gimbal control, and bounded GUIDED station control."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import math
import threading
import time
from typing import Optional

from pymavlink import mavutil

from .config import MavlinkConfig

logger = logging.getLogger(__name__)

EARTH_RADIUS_M = 6_378_137.0

# ArduPilot Copter SET_POSITION_TARGET_LOCAL_NED type_mask enabling body velocity (vx, vy, vz) + yaw_rate
TYPEMASK_VEL_AND_YAWRATE = 0b0101_1100_0111  # 1479 (0x05C7)


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Immutable snapshot of ArduPilot vehicle telemetry."""

    timestamp: float = 0.0
    connected: bool = False
    heartbeat_age_s: float = 999.0
    flight_mode: str = "UNKNOWN"
    armed: bool = False
    system_status: int = 0

    lat: float = 0.0
    lon: float = 0.0
    alt_msl_m: float = 0.0
    alt_rel_m: float = 0.0
    vx_ned_m_s: float = 0.0
    vy_ned_m_s: float = 0.0
    vz_ned_m_s: float = 0.0
    gps_fix_type: int = 0
    satellites_visible: int = 0
    hdop: float = 99.9

    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    yawspeed_deg_s: float = 0.0
    gimbal_pitch_deg: Optional[float] = None

    battery_voltage_v: float = 0.0
    battery_remaining_pct: int = -1

    @property
    def has_valid_gps(self) -> bool:
        return self.gps_fix_type >= 3 and (abs(self.lat) > 1e-6 or abs(self.lon) > 1e-6)

    @property
    def is_guided_and_armed(self) -> bool:
        return self.connected and self.armed and self.flight_mode.upper() == "GUIDED"


class ArduPilotTelemetryLink:
    """Asynchronous ArduPilot MAVLink telemetry receiver and safety-bounded GUIDED transmitter."""

    def __init__(self, config: MavlinkConfig) -> None:
        self.cfg = config
        self._conn: Optional[mavutil.mavfile] = None
        self._lock = threading.Lock()
        self._tx_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._boot_time = time.monotonic()
        self._last_heartbeat_mono: float = 0.0

        self._state = TelemetrySnapshot(
            timestamp=time.time(),
            connected=config.mock,
            heartbeat_age_s=0.0 if config.mock else 999.0,
            flight_mode="GUIDED" if config.mock else "DISCONNECTED",
            armed=True if config.mock else False,
            lat=config.mock_initial_lat if config.mock else 0.0,
            lon=config.mock_initial_lon if config.mock else 0.0,
            alt_msl_m=(120.0 + config.mock_initial_alt_m) if config.mock else 0.0,
            alt_rel_m=config.mock_initial_alt_m if config.mock else 0.0,
            gps_fix_type=3 if config.mock else 0,
            satellites_visible=16 if config.mock else 0,
            hdop=0.65 if config.mock else 99.9,
            yaw_deg=config.mock_initial_yaw_deg if config.mock else 0.0,
            gimbal_pitch_deg=-88.0 if config.mock else None,
            battery_voltage_v=22.4 if config.mock else 0.0,
            battery_remaining_pct=86 if config.mock else -1,
        )

        self._mock_vx_body = 0.0
        self._mock_vy_body = 0.0
        self._mock_yaw_rate_deg_s = 0.0
        self._mock_last_cmd_mono = 0.0

    def start(self) -> bool:
        if self._running:
            return True

        if self.cfg.mock:
            logger.info("Starting ArduPilot telemetry in MOCK simulation mode (alt=%.1fm).", self.cfg.mock_initial_alt_m)
            self._last_heartbeat_mono = time.monotonic()
            self._running = True
            self._thread = threading.Thread(target=self._mock_loop, name="mavlink-mock", daemon=True)
            self._thread.start()
            return True

        logger.info("Connecting to ArduPilot MAVLink on %s (baud=%d)...", self.cfg.connection_string, self.cfg.baud)
        try:
            self._conn = mavutil.mavlink_connection(
                self.cfg.connection_string,
                baud=self.cfg.baud,
                source_system=self.cfg.source_system,
                source_component=self.cfg.source_component,
                autoreconnect=True,
            )
        except Exception as exc:
            logger.error("Failed to open MAVLink connection '%s': %s", self.cfg.connection_string, exc)
            return False

        hb = self._conn.wait_heartbeat(timeout=self.cfg.connect_timeout_s)
        if hb is not None:
            self._last_heartbeat_mono = time.monotonic()
            self._process_message(hb)
            self._request_telemetry_streams()
            logger.info(
                "Connected to ArduPilot (sys=%d, mode=%s)",
                self._conn.target_system,
                mavutil.mode_string_v10(hb),
            )
        else:
            logger.warning(
                "No MAVLink heartbeat within %.1fs on %s; listening in background...",
                self.cfg.connect_timeout_s,
                self.cfg.connection_string,
            )

        self._running = True
        self._thread = threading.Thread(target=self._rx_loop, name="mavlink-rx", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        if self._running:
            try:
                if self.get_snapshot().is_guided_and_armed:
                    self.send_stop()
            except Exception:
                pass
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def get_snapshot(self) -> TelemetrySnapshot:
        now_mono = time.monotonic()
        with self._lock:
            if self._last_heartbeat_mono > 0.0:
                age = max(0.0, now_mono - self._last_heartbeat_mono)
                connected = age <= self.cfg.heartbeat_timeout_s
            else:
                age = 999.0
                connected = False
            return replace(self._state, heartbeat_age_s=age, connected=connected)

    def send_body_velocity_and_yaw_rate(
        self,
        vx_forward_m_s: float,
        vy_right_m_s: float,
        yaw_rate_deg_s: float,
        vz_down_m_s: float = 0.0,
    ) -> bool:
        """Send bounded body-frame velocity + yaw-rate in ArduPilot Copter GUIDED mode."""
        if self.cfg.mock:
            with self._lock:
                if not (self._state.armed and self._state.flight_mode.upper() == "GUIDED"):
                    return False
                self._mock_vx_body = float(vx_forward_m_s)
                self._mock_vy_body = float(vy_right_m_s)
                self._mock_yaw_rate_deg_s = float(yaw_rate_deg_s)
                self._mock_last_cmd_mono = time.monotonic()
            return True

        if self._conn is None:
            return False

        time_boot_ms = int((time.monotonic() - self._boot_time) * 1000.0) & 0xFFFFFFFF
        yaw_rate_rad_s = math.radians(float(yaw_rate_deg_s))

        with self._tx_lock:
            try:
                self._conn.mav.set_position_target_local_ned_send(
                    time_boot_ms,
                    self._conn.target_system or 1,
                    self._conn.target_component or 1,
                    mavutil.mavlink.MAV_FRAME_BODY_NED,
                    TYPEMASK_VEL_AND_YAWRATE,
                    0.0,
                    0.0,
                    0.0,
                    float(vx_forward_m_s),
                    float(vy_right_m_s),
                    float(vz_down_m_s),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    yaw_rate_rad_s,
                )
                return True
            except Exception as exc:
                logger.error("Failed to transmit SET_POSITION_TARGET_LOCAL_NED: %s", exc)
                return False

    def send_stop(self) -> bool:
        return self.send_body_velocity_and_yaw_rate(0.0, 0.0, 0.0, 0.0)

    def send_gimbal_pitch(self, pitch_deg: float = -88.0, yaw_deg: float = 0.0) -> bool:
        """Command ArduPilot camera mount to near-nadir pitch angle (`MAV_CMD_DO_MOUNT_CONTROL`)."""
        clamped_pitch = max(-90.0, min(0.0, float(pitch_deg)))
        if self.cfg.mock:
            with self._lock:
                self._state = replace(self._state, gimbal_pitch_deg=clamped_pitch)
            return True

        if self._conn is None:
            return False

        with self._tx_lock:
            try:
                self._conn.mav.command_long_send(
                    self._conn.target_system or 1,
                    self._conn.target_component or 1,
                    mavutil.mavlink.MAV_CMD_DO_MOUNT_CONTROL,
                    0,
                    clamped_pitch,
                    0.0,  # roll
                    float(yaw_deg),
                    0.0,
                    0.0,
                    0.0,
                    mavutil.mavlink.MAV_MOUNT_MODE_MAVLINK_TARGETING,
                )
                return True
            except Exception as exc:
                logger.error("Failed to transmit gimbal mount command: %s", exc)
                return False

    def request_flight_mode(self, mode_name: str = "GUIDED") -> bool:
        mode_upper = mode_name.strip().upper()
        if self.cfg.mock:
            with self._lock:
                self._state = replace(self._state, flight_mode=mode_upper)
                self._mock_vx_body = 0.0
                self._mock_vy_body = 0.0
                self._mock_yaw_rate_deg_s = 0.0
            return True

        if self._conn is None:
            return False

        mode_map = self._conn.mode_mapping()
        if not isinstance(mode_map, dict) or mode_upper not in mode_map:
            return False

        with self._tx_lock:
            try:
                self._conn.mav.set_mode_send(
                    self._conn.target_system or 1,
                    mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                    mode_map[mode_upper],
                )
                return True
            except Exception as exc:
                logger.error("Failed to request flight mode %s: %s", mode_upper, exc)
                return False

    def _request_telemetry_streams(self) -> None:
        if self._conn is None:
            return
        rate_hz = max(1, min(20, int(self.cfg.telemetry_rate_hz)))
        interval_us = int(1_000_000 / rate_hz)
        msg_intervals = [
            (mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, interval_us),
            (mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, interval_us),
            (mavutil.mavlink.MAVLINK_MSG_ID_GPS_RAW_INT, 500_000),
            (mavutil.mavlink.MAVLINK_MSG_ID_SYS_STATUS, 1_000_000),
        ]
        with self._tx_lock:
            for msg_id, us in msg_intervals:
                try:
                    self._conn.mav.command_long_send(
                        self._conn.target_system or 1,
                        self._conn.target_component or 1,
                        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                        0,
                        float(msg_id),
                        float(us),
                        0,
                        0,
                        0,
                        0,
                        0,
                    )
                except Exception:
                    pass

    def _send_companion_heartbeat(self) -> None:
        if self._conn is None:
            return
        with self._tx_lock:
            try:
                self._conn.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0,
                    0,
                    mavutil.mavlink.MAV_STATE_ACTIVE,
                )
            except Exception:
                pass

    def _rx_loop(self) -> None:
        last_hb_tx = 0.0
        streams_requested = self._last_heartbeat_mono > 0.0

        while self._running and self._conn is not None:
            now_mono = time.monotonic()
            if now_mono - last_hb_tx >= 1.0:
                self._send_companion_heartbeat()
                last_hb_tx = now_mono

            try:
                msg = self._conn.recv_match(blocking=True, timeout=0.1)
            except Exception:
                time.sleep(0.1)
                continue

            if msg is None:
                continue
            mtype = msg.get_type()
            if mtype == "BAD_DATA":
                continue

            if mtype == "HEARTBEAT":
                if getattr(msg, "type", 0) in (
                    mavutil.mavlink.MAV_TYPE_GCS,
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                ):
                    continue
                if not self._conn.target_system:
                    self._conn.target_system = msg.get_srcSystem()
                    self._conn.target_component = msg.get_srcComponent()
                if not streams_requested:
                    self._request_telemetry_streams()
                    streams_requested = True

            self._process_message(msg)

    def _process_message(self, msg: object) -> None:
        mtype = msg.get_type()  # type: ignore[attr-defined]
        now = time.time()

        with self._lock:
            s = self._state
            if mtype == "HEARTBEAT":
                self._last_heartbeat_mono = time.monotonic()
                armed = bool(getattr(msg, "base_mode", 0) & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                try:
                    mode_str = mavutil.mode_string_v10(msg)
                except Exception:
                    mode_str = s.flight_mode
                self._state = replace(
                    s,
                    timestamp=now,
                    connected=True,
                    flight_mode=str(mode_str),
                    armed=armed,
                    system_status=int(getattr(msg, "system_status", 0)),
                )
            elif mtype == "GLOBAL_POSITION_INT":
                lat = float(getattr(msg, "lat", 0)) * 1e-7
                lon = float(getattr(msg, "lon", 0)) * 1e-7
                alt_msl = float(getattr(msg, "alt", 0)) * 1e-3
                alt_rel = float(getattr(msg, "relative_alt", 0)) * 1e-3
                vx = float(getattr(msg, "vx", 0)) * 1e-2
                vy = float(getattr(msg, "vy", 0)) * 1e-2
                vz = float(getattr(msg, "vz", 0)) * 1e-2
                hdg_cdeg = int(getattr(msg, "hdg", 65535))
                yaw_deg = (hdg_cdeg * 0.01) % 360.0 if hdg_cdeg != 65535 else s.yaw_deg
                self._state = replace(
                    s,
                    timestamp=now,
                    lat=lat,
                    lon=lon,
                    alt_msl_m=alt_msl,
                    alt_rel_m=alt_rel,
                    vx_ned_m_s=vx,
                    vy_ned_m_s=vy,
                    vz_ned_m_s=vz,
                    yaw_deg=yaw_deg,
                )
            elif mtype == "ATTITUDE":
                self._state = replace(
                    s,
                    timestamp=now,
                    roll_deg=math.degrees(float(getattr(msg, "roll", 0.0))),
                    pitch_deg=math.degrees(float(getattr(msg, "pitch", 0.0))),
                    yaw_deg=math.degrees(float(getattr(msg, "yaw", 0.0))) % 360.0,
                    yawspeed_deg_s=math.degrees(float(getattr(msg, "yawspeed", 0.0))),
                )
            elif mtype == "GPS_RAW_INT":
                eph = getattr(msg, "eph", 9999)
                hdop = (float(eph) * 0.01) if eph not in (None, 65535) else s.hdop
                self._state = replace(
                    s,
                    timestamp=now,
                    gps_fix_type=int(getattr(msg, "fix_type", 0)),
                    satellites_visible=int(getattr(msg, "satellites_visible", 0)),
                    hdop=hdop,
                )
            elif mtype == "SYS_STATUS":
                vbatt_mv = int(getattr(msg, "voltage_battery", 0))
                vbatt_v = vbatt_mv * 1e-3 if vbatt_mv != 65535 else s.battery_voltage_v
                self._state = replace(
                    s,
                    timestamp=now,
                    battery_voltage_v=vbatt_v,
                    battery_remaining_pct=int(getattr(msg, "battery_remaining", -1)),
                )
            elif mtype == "MOUNT_STATUS":
                self._state = replace(s, timestamp=now, gimbal_pitch_deg=float(getattr(msg, "pointing_a", 0.0)) * 0.01)

    def _mock_loop(self) -> None:
        dt = 0.05
        last_t = time.monotonic()
        while self._running:
            time.sleep(dt)
            now_mono = time.monotonic()
            step_dt = min(0.2, max(0.001, now_mono - last_t))
            last_t = now_mono

            with self._lock:
                self._last_heartbeat_mono = now_mono
                if now_mono - self._mock_last_cmd_mono > 3.0:
                    self._mock_vx_body = 0.0
                    self._mock_vy_body = 0.0
                    self._mock_yaw_rate_deg_s = 0.0

                s = self._state
                yaw_deg = (s.yaw_deg + self._mock_yaw_rate_deg_s * step_dt) % 360.0
                yaw_rad = math.radians(yaw_deg)
                vn = self._mock_vx_body * math.cos(yaw_rad) - self._mock_vy_body * math.sin(yaw_rad)
                ve = self._mock_vx_body * math.sin(yaw_rad) + self._mock_vy_body * math.cos(yaw_rad)

                dlat = math.degrees((vn * step_dt) / EARTH_RADIUS_M)
                cos_lat = max(1e-6, math.cos(math.radians(s.lat)))
                dlon = math.degrees((ve * step_dt) / (EARTH_RADIUS_M * cos_lat))

                self._state = replace(
                    s,
                    timestamp=time.time(),
                    connected=True,
                    lat=s.lat + dlat,
                    lon=s.lon + dlon,
                    vx_ned_m_s=vn,
                    vy_ned_m_s=ve,
                    yaw_deg=yaw_deg,
                    yawspeed_deg_s=self._mock_yaw_rate_deg_s,
                )
