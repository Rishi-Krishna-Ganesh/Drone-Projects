"""Main real-time execution pipeline connecting video, YOLO+BoT-SORT, geo-projection, HUD, and ArduPilot."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Dict, Optional

from .alerts import AlertManager
from .ardupilot_mavlink import ArduPilotTelemetryLink
from .config import AppConfig
from .controller import TargetLockAndSafetyController
from .detector_tracker import HumanDetectorTracker
from .geo_estimator import GroundEstimate, GroundGeoEstimator
from .hud import OperatorHUD
from .logger import MissionLogger
from .video_capture import VideoStream
from .web_gcs import WebGCSServer

logger = logging.getLogger(__name__)


class UAVTrackingPipeline:
    """End-to-end UAV human detection, tracking, geo-logging, and bounded ArduPilot control loop."""

    def __init__(
        self,
        config: AppConfig,
        auto_lock_first: bool = False,
        max_frames: Optional[int] = None,
        web_gcs: bool = False,
        web_port: int = 8081,
    ) -> None:
        self.cfg = config
        self.auto_lock_first = auto_lock_first
        self.max_frames = max_frames
        self.web_gcs_enabled = web_gcs
        self.web_port = web_port

        self.alerts = AlertManager()
        self.video = VideoStream(config.video)
        self.telemetry = ArduPilotTelemetryLink(config.mavlink)
        self.detector_tracker = HumanDetectorTracker(config.detector, config.tracker)
        self.geo_estimator = GroundGeoEstimator(config.camera_geometry)
        self.controller = TargetLockAndSafetyController(config.control, self.alerts)
        self.hud = OperatorHUD(config.control, enable_window=config.output.display_hud)
        self.mission_logger: Optional[MissionLogger] = None
        self._latest_tracks: list = []
        self.web_gcs: Optional[WebGCSServer] = (
            WebGCSServer(port=web_port, command_handler=self._handle_web_command) if web_gcs else None
        )

    def run(self) -> Path:
        """Execute main loop and guarantee safe ArduPilot hover-stop & log flush on exit."""
        if not self.video.start():
            raise RuntimeError(f"Unable to open video source: {self.cfg.video.source}")

        self.telemetry.start()
        self.detector_tracker.load_model()
        if self.web_gcs is not None:
            self.web_gcs.start()

        self.mission_logger = MissionLogger(
            self.cfg.output,
            frame_width=self.video.width,
            frame_height=self.video.height,
            fps=self.video.fps,
        )

        frame_idx = 0
        fps_ema = self.video.fps
        prev_loop_t = time.monotonic()

        logger.info(
            "Pipeline running (mode=%s, follow_armed=%s). Press 'Q' or 'ESC' in HUD (or Ctrl+C) to stop.",
            self.controller.control_mode,
            self.controller.follow_enabled,
        )

        try:
            while True:
                if self.max_frames is not None and frame_idx >= self.max_frames:
                    logger.info("Reached max_frames=%d; stopping cleanly.", self.max_frames)
                    break

                ok, frame, frame_ts = self.video.read()
                if not ok or frame is None:
                    logger.info("End of video stream reached after %d frames.", frame_idx)
                    break

                now_mono = time.monotonic()
                dt_loop = max(1e-4, now_mono - prev_loop_t)
                prev_loop_t = now_mono
                inst_fps = 1.0 / dt_loop
                fps_ema = 0.90 * fps_ema + 0.10 * inst_fps

                h_img, w_img = frame.shape[:2]
                tel_snap = self.telemetry.get_snapshot()

                # 1. YOLO person detection + BoT-SORT / DeepSORT-Kalman tracking
                tracks = self.detector_tracker.process_frame(frame, frame_ts)
                self._latest_tracks = tracks

                # Optional convenience auto-lock for bench demonstrations
                if self.auto_lock_first and self.controller.locked_id is None and tracks:
                    self.controller.select_target_by_id(tracks[0].track_id, tracks, frame_ts)

                # Handle mouse click target lock from HUD
                clicked_xy = self.hud.pop_click()
                if clicked_xy is not None:
                    self.controller.select_target_at_pixel(clicked_xy[0], clicked_xy[1], tracks, frame_ts)

                # 2. Resolve locked target (active ID -> Re-ID recovery -> Kalman coasting -> lost)
                locked_target = self.controller.resolve_locked_target(
                    active_tracks=tracks,
                    detector_tracker=self.detector_tracker,
                    frame_shape=(h_img, w_img),
                    now=frame_ts,
                )

                # 3. Ground-relative GPS & slant-range projection for all visible tracks + locked target
                geo_by_id: Dict[int, GroundEstimate] = {}
                for trk in tracks:
                    geo_by_id[trk.track_id] = self.geo_estimator.estimate_target_ground_position(
                        foot_pixel_xy=trk.bottom_center_px,
                        frame_width=w_img,
                        frame_height=h_img,
                        telemetry=tel_snap,
                    )

                if locked_target is not None:
                    locked_geo = geo_by_id.get(locked_target.track_id) or self.geo_estimator.estimate_target_ground_position(
                        foot_pixel_xy=locked_target.bottom_center_px,
                        frame_width=w_img,
                        frame_height=h_img,
                        telemetry=tel_snap,
                    )
                else:
                    locked_geo = GroundEstimate(valid=False)

                # 4. Evaluate safety interlocks & bounded ArduPilot command
                decision = self.controller.compute_control(
                    locked_target=locked_target,
                    ground_est=locked_geo,
                    frame_height=h_img,
                    telemetry=tel_snap,
                    now=frame_ts,
                )

                if decision.should_transmit:
                    self.telemetry.send_body_velocity_and_yaw_rate(
                        vx_forward_m_s=decision.vx_forward_m_s,
                        vy_right_m_s=decision.vy_right_m_s,
                        yaw_rate_deg_s=decision.yaw_rate_deg_s,
                        vz_down_m_s=0.0,
                    )

                # 5. Render annotated operator HUD
                active_banners = self.alerts.active_banners(now=frame_ts)
                annotated = self.hud.render(
                    frame_bgr=frame,
                    tracks=tracks,
                    geo_by_id=geo_by_id,
                    locked_target=locked_target,
                    locked_geo=locked_geo,
                    telemetry=tel_snap,
                    control=decision,
                    alerts=active_banners,
                    fps=fps_ema,
                    is_recording=self.mission_logger.recording_enabled,
                )

                # 6. Log annotated video, GPS-tagged observation CSV, track history, and alerts
                self.mission_logger.log_frame(
                    frame_idx=frame_idx,
                    timestamp=frame_ts,
                    annotated_frame=annotated,
                    tracks=tracks,
                    geo_by_id=geo_by_id,
                    locked_target=locked_target,
                    locked_geo=locked_geo,
                    telemetry=tel_snap,
                    control=decision,
                    new_alerts=self.alerts.pop_pending_for_log(),
                )

                if self.web_gcs is not None:
                    self.web_gcs.update(
                        annotated,
                        {
                            "connected": tel_snap.connected,
                            "flight_mode": tel_snap.flight_mode,
                            "armed": tel_snap.armed,
                            "alt_rel_m": tel_snap.alt_rel_m,
                            "yaw_deg": tel_snap.yaw_deg,
                            "gps_fix_type": tel_snap.gps_fix_type,
                            "satellites_visible": tel_snap.satellites_visible,
                            "battery_voltage_v": tel_snap.battery_voltage_v,
                            "lat": tel_snap.lat,
                            "lon": tel_snap.lon,
                            "persons_in_view": len(tracks),
                            "locked_id": self.controller.locked_id,
                            "control_mode": self.controller.control_mode,
                            "target_range_m": locked_geo.slant_range_m if locked_geo.valid else 0.0,
                            "follow_enabled": self.controller.follow_enabled,
                        },
                    )

                # 7. Poll interactive operator keyboard controls
                key = self.hud.show_and_poll_key(annotated)
                if key != -1 and not self._handle_keypress(key, tracks, tel_snap, frame_ts):
                    break

                frame_idx += 1

        except KeyboardInterrupt:
            logger.info("Interrupted by operator (Ctrl+C); initiating safe hover stop...")
        finally:
            session_dir = self.mission_logger.session_dir if self.mission_logger else Path(self.cfg.output.output_dir)
            self.hud.close()
            if self.web_gcs is not None:
                self.web_gcs.stop()
            self.telemetry.stop()
            self.video.stop()
            if self.mission_logger is not None:
                self.mission_logger.close()
            logger.info("Shutdown complete. Deliverables saved to: %s", session_dir.resolve())

        return session_dir

    def _handle_keypress(self, key: int, tracks: list, tel_snap, now: float) -> bool:
        """Process HUD hotkeys. Return False if operator requested exit."""
        if key in (27, ord("q"), ord("Q")):  # ESC or Q
            return False
        if key in (9, ord("n"), ord("N")):  # Tab or N -> cycle target
            self.controller.cycle_target(tracks, now)
        elif key in (ord("u"), ord("U")):
            self.controller.unlock_target(now)
        elif key in (ord("f"), ord("F")):
            enabled = self.controller.toggle_follow(tel_snap, now)
            if not enabled:
                self.telemetry.send_stop()
        elif key in (ord("m"), ord("M")):
            self.controller.toggle_control_mode(now)
        elif key in (ord("g"), ord("G")):
            if self.telemetry.request_flight_mode("GUIDED"):
                self.alerts.emit("INFO", "REQUEST_GUIDED", "Sent MAVLink request for ArduPilot GUIDED mode", cooldown_s=0.5, now=now)
        elif key == ord(" "):  # Spacebar -> Emergency Hold
            self.controller.emergency_stop(now)
            self.telemetry.send_stop()
        elif key in (ord("r"), ord("R")) and self.mission_logger is not None:
            rec = self.mission_logger.toggle_recording()
            self.alerts.emit("INFO", "RECORDING", f"Video recording {'RESUMED' if rec else 'PAUSED'}", cooldown_s=0.2, now=now)
        return True

    def _handle_web_command(self, action: str) -> str:
        now = time.time()
        tel = self.telemetry.get_snapshot()

        if action == "toggle_follow":
            enabled = self.controller.toggle_follow(tel, now)
            if not enabled:
                self.telemetry.send_stop()
            return f"Follow {'ON' if enabled else 'OFF'}"
        if action == "toggle_mode":
            mode = self.controller.toggle_control_mode(now)
            return f"Control mode -> {mode}"
        if action == "cycle_target":
            tid = self.controller.cycle_target(self._latest_tracks, now)
            return f"Locked target #{tid}" if tid is not None else "No persons in view"
        if action == "unlock_target":
            self.controller.unlock_target(now)
            return "Target unlocked"
        if action == "mode_guided":
            self.telemetry.request_flight_mode("GUIDED")
            return "Requested GUIDED mode"
        if action == "mode_loiter":
            self.telemetry.request_flight_mode("LOITER")
            return "Requested LOITER mode"
        if action == "mode_rtl":
            self.telemetry.request_flight_mode("RTL")
            return "Requested RTL mode"
        if action == "toggle_record" and self.mission_logger is not None:
            rec = self.mission_logger.toggle_recording()
            return f"Recording {'ON' if rec else 'PAUSED'}"
        if action == "estop":
            self.controller.emergency_stop(now)
            self.telemetry.send_stop()
            return "EMERGENCY HOVER STOP SENT"
        return f"Unknown action: {action}"
