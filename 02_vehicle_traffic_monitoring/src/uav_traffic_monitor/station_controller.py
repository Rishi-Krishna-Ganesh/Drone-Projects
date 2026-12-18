"""Safety-bounded ArduPilot station-keeping & road-alignment controller for aerial traffic monitoring."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Optional, Tuple

from .ardupilot_mavlink import TelemetrySnapshot
from .config import StationControlConfig
from .geo_projection import ned_distance_between_latlon, offset_latlon_by_ned, shortest_angle_diff_deg

logger = logging.getLogger(__name__)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


@dataclass(frozen=True)
class StationControlDecision:
    station_hold_enabled: bool = False
    command_active: bool = False
    should_transmit: bool = False
    inhibit_reason: str = "OBSERVE_ONLY"
    vx_forward_m_s: float = 0.0
    vy_right_m_s: float = 0.0
    yaw_rate_deg_s: float = 0.0
    anchor_drift_m: float = 0.0
    excursion_from_origin_m: float = 0.0
    locked_yaw_deg: float = 0.0


class TrafficStationController:
    """Maintains stable GPS observation position & locked road heading over an intersection.

    Virtual counting lines and polygons rely on consistent camera framing. When armed (`H` key),
    this controller holds the UAV over a locked GPS station anchor and road azimuth, while allowing
    bounded operator framing nudges (`W/A/S/D` and `[` / `]`) inside a strict geofence leash.
    """

    def __init__(self, config: StationControlConfig) -> None:
        self.cfg = config
        self.station_hold_enabled: bool = bool(config.engage_on_start)

        self._engage_origin_latlon: Optional[Tuple[float, float]] = None
        self._anchor_latlon: Optional[Tuple[float, float]] = None
        self.locked_yaw_deg: float = 0.0

        self._last_cmd_ts: float = 0.0
        self._was_commanding: bool = False

    def toggle_station_hold(self, telemetry: TelemetrySnapshot) -> bool:
        self.station_hold_enabled = not self.station_hold_enabled
        if self.station_hold_enabled:
            self.locked_yaw_deg = telemetry.yaw_deg
            if telemetry.has_valid_gps:
                self._engage_origin_latlon = (telemetry.lat, telemetry.lon)
                self._anchor_latlon = (telemetry.lat, telemetry.lon)
            logger.warning(
                "STATION_HOLD armed over intersection (locked_yaw=%.1f deg, max_leash=%.0fm)",
                self.locked_yaw_deg,
                self.cfg.max_excursion_m,
            )
        else:
            self._engage_origin_latlon = None
            self._anchor_latlon = None
            logger.info("STATION_HOLD disarmed -> OBSERVE_ONLY")
        return self.station_hold_enabled

    def emergency_stop(self) -> None:
        self.station_hold_enabled = False
        self._engage_origin_latlon = None
        self._anchor_latlon = None
        logger.error("OPERATOR EMERGENCY HOLD -> zero velocity hover command issued!")

    def nudge_framing_body(self, forward_m: float, right_m: float, telemetry: TelemetrySnapshot) -> bool:
        """Shift the GPS observation anchor in body-aligned coordinates (bounded by max_excursion_m)."""
        if not self.station_hold_enabled or self._anchor_latlon is None or self._engage_origin_latlon is None:
            return False

        yaw_rad = math.radians(telemetry.yaw_deg)
        dn = forward_m * math.cos(yaw_rad) - right_m * math.sin(yaw_rad)
        de = forward_m * math.sin(yaw_rad) + right_m * math.cos(yaw_rad)
        cand_lat, cand_lon = offset_latlon_by_ned(self._anchor_latlon[0], self._anchor_latlon[1], dn, de)

        _, _, new_excursion = ned_distance_between_latlon(
            self._engage_origin_latlon[0],
            self._engage_origin_latlon[1],
            cand_lat,
            cand_lon,
        )
        if new_excursion > self.cfg.max_excursion_m:
            logger.warning("Framing nudge rejected: would exceed %.0fm geofence leash.", self.cfg.max_excursion_m)
            return False

        self._anchor_latlon = (cand_lat, cand_lon)
        return True

    def adjust_locked_heading(self, delta_deg: float) -> float:
        self.locked_yaw_deg = (self.locked_yaw_deg + delta_deg) % 360.0
        return self.locked_yaw_deg

    def compute_control(self, telemetry: TelemetrySnapshot, now: float) -> StationControlDecision:
        period_s = 1.0 / max(1.0, self.cfg.command_rate_hz)
        due_for_tx = (now - self._last_cmd_ts) >= (0.92 * period_s)

        if self.station_hold_enabled and self._engage_origin_latlon is None and telemetry.has_valid_gps:
            self._engage_origin_latlon = (telemetry.lat, telemetry.lon)
            self._anchor_latlon = (telemetry.lat, telemetry.lon)
            self.locked_yaw_deg = telemetry.yaw_deg

        excursion_m = 0.0
        if self._engage_origin_latlon is not None and telemetry.has_valid_gps:
            _, _, excursion_m = ned_distance_between_latlon(
                self._engage_origin_latlon[0],
                self._engage_origin_latlon[1],
                telemetry.lat,
                telemetry.lon,
            )

        def _inhibit(reason: str) -> StationControlDecision:
            send_stop = self._was_commanding
            self._was_commanding = False
            if send_stop:
                self._last_cmd_ts = now
            return StationControlDecision(
                station_hold_enabled=self.station_hold_enabled,
                command_active=False,
                should_transmit=send_stop,
                inhibit_reason=reason,
                excursion_from_origin_m=excursion_m,
                locked_yaw_deg=self.locked_yaw_deg,
            )

        if not self.station_hold_enabled:
            return _inhibit("OBSERVE_ONLY")
        if not telemetry.connected:
            return _inhibit("TELEMETRY_TIMEOUT")

        if self.cfg.require_guided_mode:
            if not telemetry.armed:
                return _inhibit("DISARMED")
            if telemetry.flight_mode.upper() != "GUIDED":
                if self._was_commanding:
                    self.station_hold_enabled = False
                    logger.error("Pilot switched mode to %s -> STATION_HOLD auto-disengaged!", telemetry.flight_mode)
                    return _inhibit(f"PILOT_OVERRIDE_{telemetry.flight_mode}")
                return _inhibit(f"MODE_{telemetry.flight_mode}")

        if not (self.cfg.min_altitude_m <= telemetry.alt_rel_m <= self.cfg.max_altitude_m):
            return _inhibit("ALTITUDE_LIMIT")
        if telemetry.gps_fix_type < self.cfg.min_gps_fix_type or not telemetry.has_valid_gps:
            return _inhibit("GPS_FIX_LOW")
        if excursion_m > self.cfg.max_excursion_m:
            return _inhibit("MAX_EXCURSION_REACHED")

        # Heading hold toward locked road azimuth
        yaw_err = shortest_angle_diff_deg(self.locked_yaw_deg, telemetry.yaw_deg)
        if abs(yaw_err) <= self.cfg.heading_deadband_deg:
            cmd_yaw_rate = 0.0
        else:
            cmd_yaw_rate = _clamp(
                self.cfg.kp_heading_hold * yaw_err,
                -self.cfg.max_yaw_rate_deg_s,
                self.cfg.max_yaw_rate_deg_s,
            )

        # Position hold toward intersection GPS anchor
        cmd_vx = 0.0
        cmd_vy = 0.0
        anchor_drift = 0.0
        if self._anchor_latlon is not None:
            err_n, err_e, anchor_drift = ned_distance_between_latlon(
                telemetry.lat,
                telemetry.lon,
                self._anchor_latlon[0],
                self._anchor_latlon[1],
            )
            if anchor_drift > self.cfg.position_deadband_m:
                vn_cmd = self.cfg.kp_position_hold * err_n
                ve_cmd = self.cfg.kp_position_hold * err_e
                # Rotate NED velocity into UAV body frame (Forward, Right)
                yaw_rad = math.radians(telemetry.yaw_deg)
                vx_raw = vn_cmd * math.cos(yaw_rad) + ve_cmd * math.sin(yaw_rad)
                vy_raw = -vn_cmd * math.sin(yaw_rad) + ve_cmd * math.cos(yaw_rad)

                # Cap vector magnitude strictly to max_horizontal_speed_m_s
                spd = math.hypot(vx_raw, vy_raw)
                if spd > self.cfg.max_horizontal_speed_m_s:
                    scale = self.cfg.max_horizontal_speed_m_s / spd
                    vx_raw *= scale
                    vy_raw *= scale
                cmd_vx, cmd_vy = vx_raw, vy_raw

        if due_for_tx:
            self._last_cmd_ts = now
            self._was_commanding = True

        return StationControlDecision(
            station_hold_enabled=True,
            command_active=True,
            should_transmit=due_for_tx,
            inhibit_reason="ACTIVE",
            vx_forward_m_s=cmd_vx,
            vy_right_m_s=cmd_vy,
            yaw_rate_deg_s=cmd_yaw_rate,
            anchor_drift_m=anchor_drift,
            excursion_from_origin_m=excursion_m,
            locked_yaw_deg=self.locked_yaw_deg,
        )
