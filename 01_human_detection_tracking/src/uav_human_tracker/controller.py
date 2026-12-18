"""Target lock manager, PD visual servoing controller, and multi-layer ArduPilot safety supervisor."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .alerts import AlertManager
from .ardupilot_mavlink import TelemetrySnapshot
from .config import ControlConfig
from .detector_tracker import HumanDetectorTracker
from .geo_estimator import GroundEstimate, GroundGeoEstimator, ned_distance_between_latlon
from .kalman_reid import TrackedPerson


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _apply_deadband(error: float, deadband: float) -> float:
    if abs(error) <= deadband:
        return 0.0
    return math.copysign(abs(error) - deadband, error)


@dataclass(frozen=True)
class ControlDecision:
    """Output of the visual servoing and safety supervisor for one control cycle."""

    follow_enabled: bool = False
    control_mode: str = "yaw_only"
    command_active: bool = False
    should_transmit: bool = False
    inhibit_reason: str = "OBSERVE_ONLY"
    vx_forward_m_s: float = 0.0
    vy_right_m_s: float = 0.0
    yaw_rate_deg_s: float = 0.0
    excursion_from_engage_m: float = 0.0


class TargetLockAndSafetyController:
    """Manages operator target selection, Re-ID recovery, and safety-bounded autopilot commands."""

    def __init__(
        self,
        config: ControlConfig,
        alerts: AlertManager,
    ) -> None:
        self.cfg = config
        self.alerts = alerts

        self.follow_enabled: bool = bool(config.engage_on_start)
        self.control_mode: str = config.mode
        self.locked_id: Optional[int] = None

        # Saved appearance & kinematics of locked target for occlusion coasting & Re-ID
        self._locked_embedding: Optional[np.ndarray] = None
        self._locked_last_center: Tuple[float, float] = (0.0, 0.0)
        self._locked_last_seen_ts: float = 0.0
        self._had_persons_visible: bool = False

        # Geofence leash origin (recorded when FOLLOW is engaged)
        self._engage_origin_latlon: Optional[Tuple[float, float]] = None

        # Slew-rate & transmit scheduling state
        self._prev_vx: float = 0.0
        self._prev_vy: float = 0.0
        self._prev_yaw_rate: float = 0.0
        self._last_cmd_ts: float = 0.0
        self._was_commanding: bool = False

    # ------------------------------------------------------------------
    # Operator Target Selection & Mode Toggles
    # ------------------------------------------------------------------

    def select_target_by_id(self, track_id: int, tracks: Sequence[TrackedPerson], now: float) -> None:
        self.locked_id = track_id
        for t in tracks:
            if t.track_id == track_id:
                if t.embedding is not None:
                    self._locked_embedding = t.embedding.copy()
                self._locked_last_center = t.center_px
                self._locked_last_seen_ts = now
                break
        self.alerts.emit("INFO", "TARGET_LOCKED", f"Operator locked onto Target ID #{track_id}", cooldown_s=0.1, now=now)

    def select_target_at_pixel(
        self,
        x_px: int,
        y_px: int,
        tracks: Sequence[TrackedPerson],
        now: float,
    ) -> Optional[int]:
        """Select the person bounding box clicked by the operator (or nearest box within 35 px)."""
        best_id: Optional[int] = None
        best_dist = 1e9
        for trk in tracks:
            x1, y1, x2, y2 = trk.smoothed_bbox_xyxy
            if x1 <= x_px <= x2 and y1 <= y_px <= y2:
                cx, cy = trk.center_px
                d = math.hypot(x_px - cx, y_px - cy)
                if d < best_dist:
                    best_dist = d
                    best_id = trk.track_id

        if best_id is None:
            for trk in tracks:
                cx, cy = trk.center_px
                d = math.hypot(x_px - cx, y_px - cy)
                if d <= 45.0 and d < best_dist:
                    best_dist = d
                    best_id = trk.track_id

        if best_id is not None:
            self.select_target_by_id(best_id, tracks, now)
        return best_id

    def cycle_target(self, tracks: Sequence[TrackedPerson], now: float) -> Optional[int]:
        if not tracks:
            return None
        ids = [t.track_id for t in tracks]
        if self.locked_id not in ids:
            next_id = ids[0]
        else:
            idx = (ids.index(self.locked_id) + 1) % len(ids)
            next_id = ids[idx]
        self.select_target_by_id(next_id, tracks, now)
        return next_id

    def unlock_target(self, now: float) -> None:
        if self.locked_id is not None:
            old = self.locked_id
            self.locked_id = None
            self._locked_embedding = None
            self.alerts.emit("INFO", "TARGET_UNLOCKED", f"Unlocked Target ID #{old}", cooldown_s=0.1, now=now)

    def toggle_follow(self, telemetry: TelemetrySnapshot, now: float) -> bool:
        self.follow_enabled = not self.follow_enabled
        if self.follow_enabled:
            if telemetry.has_valid_gps:
                self._engage_origin_latlon = (telemetry.lat, telemetry.lon)
            else:
                self._engage_origin_latlon = None
            self.alerts.emit(
                "WARNING",
                "FOLLOW_ENGAGED",
                f"Autopilot FOLLOW armed ({self.control_mode.upper()}) - safety limits active",
                cooldown_s=0.1,
                now=now,
            )
        else:
            self._engage_origin_latlon = None
            self._reset_slew()
            self.alerts.emit(
                "INFO",
                "FOLLOW_DISENGAGED",
                "Returned to OBSERVE_ONLY mode (hover hold sent)",
                cooldown_s=0.1,
                now=now,
            )
        return self.follow_enabled

    def emergency_stop(self, now: float) -> None:
        self.follow_enabled = False
        self._engage_origin_latlon = None
        self._reset_slew()
        self.alerts.emit("CRITICAL", "EMERGENCY_HOLD", "Operator triggered EMERGENCY HOLD - zero velocity sent!", cooldown_s=0.0, now=now)

    def toggle_control_mode(self, now: float) -> str:
        self.control_mode = "yaw_and_position" if self.control_mode == "yaw_only" else "yaw_only"
        self._reset_slew()
        self.alerts.emit("INFO", "CONTROL_MODE", f"Switched control mode to {self.control_mode.upper()}", cooldown_s=0.1, now=now)
        return self.control_mode

    def _reset_slew(self) -> None:
        self._prev_vx = 0.0
        self._prev_vy = 0.0
        self._prev_yaw_rate = 0.0

    # ------------------------------------------------------------------
    # Target Resolution (Active -> Re-ID Recovery -> Coasting -> Lost)
    # ------------------------------------------------------------------

    def resolve_locked_target(
        self,
        active_tracks: Sequence[TrackedPerson],
        detector_tracker: HumanDetectorTracker,
        frame_shape: Tuple[int, int],
        now: float,
    ) -> Optional[TrackedPerson]:
        """Resolve current state of the operator-selected target across frames and occlusions."""
        # Emit general person presence alert on initial sighting
        if active_tracks and not self._had_persons_visible:
            self._had_persons_visible = True
            self.alerts.emit(
                "INFO",
                "PERSON_DETECTED",
                f"Detected {len(active_tracks)} person(s) in aerial view",
                cooldown_s=5.0,
                now=now,
            )
        elif not active_tracks:
            self._had_persons_visible = False

        if self.locked_id is None:
            return None

        # 1. Exact ID match in active detections
        for trk in active_tracks:
            if trk.track_id == self.locked_id:
                if trk.embedding is not None:
                    if self._locked_embedding is None:
                        self._locked_embedding = trk.embedding.copy()
                    else:
                        blended = 0.85 * self._locked_embedding + 0.15 * trk.embedding
                        norm = float(np.linalg.norm(blended))
                        if norm > 1e-6:
                            self._locked_embedding = (blended / norm).astype(np.float32)
                self._locked_last_center = trk.center_px
                self._locked_last_seen_ts = now
                return trk

        elapsed_missing = now - self._locked_last_seen_ts

        # 2. Try Appearance + Spatial Re-ID recovery against new candidate IDs
        if elapsed_missing <= detector_tracker.trk_cfg.max_reid_age_s:
            reid_match = detector_tracker.try_reidentify_target(
                lost_embedding=self._locked_embedding,
                last_center_px=self._locked_last_center,
                candidates=active_tracks,
                frame_shape=frame_shape,
                exclude_old_id=self.locked_id,
            )
            if reid_match is not None:
                old_id = self.locked_id
                self.locked_id = reid_match.track_id
                self._locked_last_center = reid_match.center_px
                self._locked_last_seen_ts = now
                self.alerts.emit(
                    "INFO",
                    "TARGET_REACQUIRED",
                    f"Re-acquired target via Re-ID (#{old_id} -> #{self.locked_id})",
                    cooldown_s=0.5,
                    now=now,
                )
                return reid_match

        # 3. Bounded Kalman coasting prediction during brief occlusion
        if elapsed_missing <= self.cfg.coasting_timeout_s:
            coasting = detector_tracker.predict_coasting_track(self.locked_id, frame_shape, now)
            if coasting is not None:
                self.alerts.emit(
                    "WARNING",
                    "TARGET_COASTING",
                    f"Target #{self.locked_id} occluded ({elapsed_missing:.1f}s) - Kalman coasting",
                    cooldown_s=1.5,
                    now=now,
                )
                return coasting

        # 4. Target lost beyond coasting timeout
        lost_id = self.locked_id
        self.locked_id = None
        self._locked_embedding = None
        self._reset_slew()
        self.alerts.emit(
            "CRITICAL",
            "TARGET_LOST",
            f"Target #{lost_id} lost after {elapsed_missing:.1f}s - holding position",
            cooldown_s=0.5,
            now=now,
        )
        return None

    # ------------------------------------------------------------------
    # Safety Interlocks & Visual Servoing Control Law
    # ------------------------------------------------------------------

    def compute_control(
        self,
        locked_target: Optional[TrackedPerson],
        ground_est: GroundEstimate,
        frame_height: int,
        telemetry: TelemetrySnapshot,
        now: float,
    ) -> ControlDecision:
        """Evaluate all safety interlocks and compute bounded ArduPilot velocity / yaw-rate commands."""
        period_s = 1.0 / max(1.0, self.cfg.command_rate_hz)
        dt_cmd = now - self._last_cmd_ts if self._last_cmd_ts > 0.0 else period_s
        due_for_tx = dt_cmd >= (0.92 * period_s)

        # Compute horizontal excursion from FOLLOW engagement point
        excursion_m = 0.0
        if self._engage_origin_latlon is not None and telemetry.has_valid_gps:
            _, _, excursion_m = ned_distance_between_latlon(
                self._engage_origin_latlon[0],
                self._engage_origin_latlon[1],
                telemetry.lat,
                telemetry.lon,
            )
        elif self.follow_enabled and self._engage_origin_latlon is None and telemetry.has_valid_gps:
            self._engage_origin_latlon = (telemetry.lat, telemetry.lon)

        # Helper to return inhibited decision (and send one immediate zero-velocity stop if transitioning from active)
        def _inhibit(reason: str) -> ControlDecision:
            self._reset_slew()
            send_stop_now = self._was_commanding
            self._was_commanding = False
            if send_stop_now:
                self._last_cmd_ts = now
            return ControlDecision(
                follow_enabled=self.follow_enabled,
                control_mode=self.control_mode,
                command_active=False,
                should_transmit=send_stop_now,
                inhibit_reason=reason,
                vx_forward_m_s=0.0,
                vy_right_m_s=0.0,
                yaw_rate_deg_s=0.0,
                excursion_from_engage_m=excursion_m,
            )

        if not self.follow_enabled:
            return _inhibit("OBSERVE_ONLY")

        if not telemetry.connected:
            self.alerts.emit("CRITICAL", "TELEMETRY_LOST", "MAVLink heartbeat timeout - control inhibited!", cooldown_s=2.0, now=now)
            return _inhibit("TELEMETRY_TIMEOUT")

        if self.cfg.require_guided_mode:
            if not telemetry.armed:
                self.alerts.emit("WARNING", "NOT_ARMED", "UAV is DISARMED - control inhibited", cooldown_s=4.0, now=now)
                return _inhibit("DISARMED")
            if telemetry.flight_mode.upper() != "GUIDED":
                # If pilot flipped RC switch out of GUIDED, automatically disarm FOLLOW for safety!
                if self._was_commanding:
                    self.follow_enabled = False
                    self.alerts.emit(
                        "CRITICAL",
                        "PILOT_OVERRIDE",
                        f"Pilot switched to {telemetry.flight_mode} - FOLLOW auto-disengaged!",
                        cooldown_s=0.5,
                        now=now,
                    )
                    return _inhibit(f"PILOT_OVERRIDE_{telemetry.flight_mode}")
                self.alerts.emit(
                    "WARNING",
                    "REQUIRE_GUIDED",
                    f"ArduPilot mode is {telemetry.flight_mode} (need GUIDED to transmit)",
                    cooldown_s=4.0,
                    now=now,
                )
                return _inhibit(f"MODE_{telemetry.flight_mode}")

        if not (self.cfg.min_altitude_m <= telemetry.alt_rel_m <= self.cfg.max_altitude_m):
            self.alerts.emit(
                "WARNING",
                "ALTITUDE_GATE",
                f"Altitude {telemetry.alt_rel_m:.1f}m outside [{self.cfg.min_altitude_m}, {self.cfg.max_altitude_m}]m gate",
                cooldown_s=3.0,
                now=now,
            )
            return _inhibit("ALTITUDE_LIMIT")

        if excursion_m > self.cfg.max_excursion_m:
            self.alerts.emit(
                "CRITICAL",
                "GEOFENCE_LEASH",
                f"Max demonstration radius ({self.cfg.max_excursion_m:.0f}m) reached - holding hover!",
                cooldown_s=2.5,
                now=now,
            )
            return _inhibit("MAX_EXCURSION_REACHED")

        if locked_target is None:
            return _inhibit("NO_LOCKED_TARGET")

        if locked_target.is_coasting:
            # During occlusion coasting, hold zero velocity so the drone never chases a blind extrapolation
            return _inhibit("TARGET_COASTING_HOLD")

        # ------------------------------------------------------------------
        # Bounded PD Visual Servoing Law
        # ------------------------------------------------------------------
        err_x, err_y = locked_target.norm_error_xy
        vel_x, _ = locked_target.norm_velocity_xy

        eff_err_x = _apply_deadband(err_x, self.cfg.deadband_x)
        if eff_err_x == 0.0:
            raw_yaw_rate = 0.0
        else:
            raw_yaw_rate = self.cfg.kp_yaw * eff_err_x + self.cfg.kd_yaw * vel_x

        target_yaw_rate = _clamp(
            raw_yaw_rate,
            -self.cfg.max_yaw_rate_deg_s,
            self.cfg.max_yaw_rate_deg_s,
        )

        target_vx = 0.0
        target_vy = 0.0

        if self.control_mode == "yaw_and_position":
            if telemetry.gps_fix_type < self.cfg.min_gps_fix_type:
                self.alerts.emit(
                    "WARNING",
                    "GPS_FIX_LOW",
                    "3D GPS fix required for position commands - falling back to yaw-only",
                    cooldown_s=4.0,
                    now=now,
                )
            else:
                if self.cfg.use_geo_distance_hold and ground_est.valid:
                    dist_err = ground_est.horizontal_distance_m - self.cfg.desired_ground_distance_m
                    if abs(dist_err) > 1.2:
                        target_vx = self.cfg.kp_forward_geo * dist_err
                else:
                    # Image-space pitch/standoff fallback using vertical offset + apparent bbox height
                    y_offset = (self.cfg.desired_norm_y - err_y)
                    eff_y = _apply_deadband(y_offset, self.cfg.deadband_y)
                    bbox_h = locked_target.smoothed_bbox_xyxy[3] - locked_target.smoothed_bbox_xyxy[1]
                    h_ratio = bbox_h / max(1.0, float(frame_height))
                    size_err = self.cfg.desired_bbox_height_ratio - h_ratio
                    target_vx = self.cfg.kp_forward_img * (0.65 * eff_y + 0.35 * size_err)

                target_vy = self.cfg.kp_lateral * eff_err_x

                target_vx = _clamp(target_vx, -self.cfg.max_forward_speed_m_s, self.cfg.max_forward_speed_m_s)
                target_vy = _clamp(target_vy, -self.cfg.max_lateral_speed_m_s, self.cfg.max_lateral_speed_m_s)

        # Apply smooth slew-rate (acceleration) limiting
        slew_dt = _clamp(dt_cmd, 0.02, 0.25)
        max_dv = self.cfg.max_accel_m_s2 * slew_dt
        max_dyaw = self.cfg.max_yaw_accel_deg_s2 * slew_dt

        cmd_vx = _clamp(target_vx, self._prev_vx - max_dv, self._prev_vx + max_dv)
        cmd_vy = _clamp(target_vy, self._prev_vy - max_dv, self._prev_vy + max_dv)
        cmd_yaw_rate = _clamp(target_yaw_rate, self._prev_yaw_rate - max_dyaw, self._prev_yaw_rate + max_dyaw)

        # Final hard safety clamp
        cmd_vx = _clamp(cmd_vx, -self.cfg.max_forward_speed_m_s, self.cfg.max_forward_speed_m_s)
        cmd_vy = _clamp(cmd_vy, -self.cfg.max_lateral_speed_m_s, self.cfg.max_lateral_speed_m_s)
        cmd_yaw_rate = _clamp(cmd_yaw_rate, -self.cfg.max_yaw_rate_deg_s, self.cfg.max_yaw_rate_deg_s)

        if due_for_tx:
            self._prev_vx = cmd_vx
            self._prev_vy = cmd_vy
            self._prev_yaw_rate = cmd_yaw_rate
            self._last_cmd_ts = now
            self._was_commanding = True

        return ControlDecision(
            follow_enabled=True,
            control_mode=self.control_mode,
            command_active=True,
            should_transmit=due_for_tx,
            inhibit_reason="ACTIVE",
            vx_forward_m_s=cmd_vx,
            vy_right_m_s=cmd_vy,
            yaw_rate_deg_s=cmd_yaw_rate,
            excursion_from_engage_m=excursion_m,
        )
