"""End-to-end runtime pipeline for UAV Vehicle Detection, Traffic Analytics, and ArduPilot Station Control."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Dict, Optional

from .ardupilot_mavlink import ArduPilotTelemetryLink, TelemetrySnapshot
from .config import AppConfig, CountingLineSpec
from .geo_projection import AerialGeoProjector
from .hud import TrafficHUD
from .reporting import TrafficDeliverablesExporter
from .station_controller import TrafficStationController
from .traffic_analytics import TrafficAnalyticsEngine
from .vehicle_tracker import CANONICAL_VEHICLE_CATEGORIES, VehicleDetectorTracker
from .video_capture import VideoStream
from .web_gcs import WebGCSServer

logger = logging.getLogger(__name__)


class UAVTrafficPipeline:
    """Connects video stream, YOLO+ByteTrack/BoT-SORT, traffic analytics, HUD, reports & ArduPilot."""

    def __init__(
        self,
        config: AppConfig,
        max_frames: Optional[int] = None,
        web_gcs: bool = False,
        web_port: int = 8080,
    ) -> None:
        self.cfg = config
        self.max_frames = max_frames
        self.web_gcs_enabled = web_gcs
        self.web_port = web_port

        self.video = VideoStream(config.video)
        self.telemetry = ArduPilotTelemetryLink(config.mavlink)
        self.geo_projector = AerialGeoProjector(config.camera_geometry)
        self.vehicle_tracker = VehicleDetectorTracker(
            config.detector,
            config.tracker,
            queue_speed_thres_kmh=config.analytics.queue_speed_thres_kmh,
        )
        self.analytics = TrafficAnalyticsEngine(
            config.analytics,
            min_track_age_for_count=config.tracker.min_track_age_for_count,
        )
        self.station_ctrl = TrafficStationController(config.station_control)
        self.hud = TrafficHUD(config.station_control, enable_window=config.output.display_hud)
        self.exporter: Optional[TrafficDeliverablesExporter] = None
        self.web_gcs: Optional[WebGCSServer] = (
            WebGCSServer(port=web_port, command_handler=self._handle_web_command) if web_gcs else None
        )

    def run(self) -> Dict[str, Path]:
        if not self.video.start():
            raise RuntimeError(f"Unable to open video source: {self.cfg.video.source}")

        self.telemetry.start()
        self.vehicle_tracker.load_model()
        if self.web_gcs is not None:
            self.web_gcs.start()

        self.exporter = TrafficDeliverablesExporter(
            output_cfg=self.cfg.output,
            analytics_cfg=self.cfg.analytics,
            frame_width=self.video.width,
            frame_height=self.video.height,
            fps=self.video.fps,
        )

        frame_idx = 0
        fps_ema = self.video.fps
        prev_mono = time.monotonic()
        last_tel_snap = self.telemetry.get_snapshot()

        logger.info("Traffic monitoring pipeline active. Press 'Q' or 'ESC' in HUD (or Ctrl+C) to finish & export reports.")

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
                dt_loop = max(1e-4, now_mono - prev_mono)
                prev_mono = now_mono
                fps_ema = 0.90 * fps_ema + 0.10 * (1.0 / dt_loop)

                h_img, w_img = frame.shape[:2]
                last_tel_snap = self.telemetry.get_snapshot()

                # Check if operator added an interactive custom counting line on the HUD
                new_line_pts = self.hud.pop_new_custom_line()
                if new_line_pts is not None:
                    self._add_runtime_counting_line(new_line_pts[0], new_line_pts[1], w_img, h_img)

                # 1. Ground Sample Distance (meters/pixel) from UAV telemetry altitude & camera FOV
                gsd_m_per_px = self.geo_projector.compute_gsd_m_per_px(w_img, last_tel_snap)

                # 2. Multi-class YOLO vehicle detection + ByteTrack / BoT-SORT tracking
                vehicles = self.vehicle_tracker.process_frame(frame, frame_ts, gsd_m_per_px)
                newly_completed = self.vehicle_tracker.pop_completed_trajectories()

                # 3. Line-crossing counts, polygonal zone occupancy/queues/congestion, turning movements
                line_statuses, zone_metrics, overall_cong, flow_vpm = self.analytics.update(
                    vehicles=vehicles,
                    newly_completed=newly_completed,
                    frame_width=w_img,
                    frame_height=h_img,
                    gsd_m_per_px=gsd_m_per_px,
                    geo_projector=self.geo_projector,
                    telemetry=last_tel_snap,
                    timestamp=frame_ts,
                )

                # 4. Safety-bounded ArduPilot station-keeping & road-alignment control
                ctrl_decision = self.station_ctrl.compute_control(last_tel_snap, time.time())
                if ctrl_decision.should_transmit:
                    self.telemetry.send_body_velocity_and_yaw_rate(
                        vx_forward_m_s=ctrl_decision.vx_forward_m_s,
                        vy_right_m_s=ctrl_decision.vy_right_m_s,
                        yaw_rate_deg_s=ctrl_decision.yaw_rate_deg_s,
                        vz_down_m_s=0.0,
                    )

                # 5. Render HUD & record annotated footage
                annotated = self.hud.render(
                    frame_bgr=frame,
                    vehicles=vehicles,
                    line_statuses=line_statuses,
                    zone_metrics=zone_metrics,
                    class_counts=self.analytics.unique_detected_counts_by_class(),
                    turning_counts=self.analytics.turning_summary_counts(),
                    overall_congestion=overall_cong,
                    rolling_flow_vpm=flow_vpm,
                    gsd_m_per_px=gsd_m_per_px,
                    telemetry=last_tel_snap,
                    station_ctrl=ctrl_decision,
                    now_ts=frame_ts,
                    fps=fps_ema,
                    is_recording=self.exporter.recording_enabled,
                )
                self.exporter.write_video_frame(annotated)

                if self.web_gcs is not None:
                    self.web_gcs.update(
                        annotated,
                        {
                            "connected": last_tel_snap.connected,
                            "flight_mode": last_tel_snap.flight_mode,
                            "armed": last_tel_snap.armed,
                            "alt_rel_m": last_tel_snap.alt_rel_m,
                            "yaw_deg": last_tel_snap.yaw_deg,
                            "gps_fix_type": last_tel_snap.gps_fix_type,
                            "satellites_visible": last_tel_snap.satellites_visible,
                            "battery_voltage_v": last_tel_snap.battery_voltage_v,
                            "lat": last_tel_snap.lat,
                            "lon": last_tel_snap.lon,
                            "active_vehicles": len(vehicles),
                            "total_crossings": sum(l.total_count for l in line_statuses),
                            "rolling_flow_vpm": flow_vpm,
                            "overall_congestion": overall_cong,
                            "station_hold_enabled": self.station_ctrl.station_hold_enabled,
                        },
                    )

                # 6. Poll operator hotkeys
                key = self.hud.show_and_poll_key(annotated)
                if key != -1 and not self._handle_keypress(key, last_tel_snap):
                    break

                frame_idx += 1

        except KeyboardInterrupt:
            logger.info("Operator interrupted (Ctrl+C); exporting traffic deliverables and issuing hover stop...")
        finally:
            # Flush still-active trajectories so turning movement & corridor clustering capture full run
            remaining = self.vehicle_tracker.flush_all_remaining_trajectories()
            self.analytics.ingest_final_trajectories(remaining)

            self.hud.close()
            if self.web_gcs is not None:
                self.web_gcs.stop()
            self.telemetry.stop()
            self.video.stop()

            exported: Dict[str, Path] = {}
            if self.exporter is not None:
                exported = self.exporter.finalize_and_export(
                    engine=self.analytics,
                    geo_projector=self.geo_projector,
                    reference_telemetry=last_tel_snap,
                )

        return exported

    def _add_runtime_counting_line(
        self,
        p1_px: tuple[int, int],
        p2_px: tuple[int, int],
        w_img: int,
        h_img: int,
    ) -> None:
        idx = len(self.cfg.analytics.counting_lines) + 1
        name = f"Custom_Line_{idx}"
        spec = CountingLineSpec(
            name=name,
            p1_norm=[p1_px[0] / max(1.0, float(w_img)), p1_px[1] / max(1.0, float(h_img))],
            p2_norm=[p2_px[0] / max(1.0, float(w_img)), p2_px[1] / max(1.0, float(h_img))],
        )
        self.cfg.analytics.counting_lines.append(spec)
        self.analytics._line_totals[name] = {
            "total": 0,
            "forward": 0,
            "reverse": 0,
            "by_class": {c: 0 for c in CANONICAL_VEHICLE_CATEGORIES},
            "last_ts": -1e9,
        }
        logger.info("Added interactive counting line '%s' (%s -> %s)", name, p1_px, p2_px)

    def _handle_keypress(self, key: int, tel_snap: TelemetrySnapshot) -> bool:
        step_m = self.cfg.station_control.nudge_step_m
        yaw_step = self.cfg.station_control.yaw_step_deg

        if key in (27, ord("q"), ord("Q")):
            return False
        if key in (ord("h"), ord("H")):
            on = self.station_ctrl.toggle_station_hold(tel_snap)
            if not on:
                self.telemetry.send_stop()
        elif key in (ord("w"), ord("W")):
            self.station_ctrl.nudge_framing_body(+step_m, 0.0, tel_snap)
        elif key in (ord("s"), ord("S")):
            self.station_ctrl.nudge_framing_body(-step_m, 0.0, tel_snap)
        elif key in (ord("a"), ord("A")):
            self.station_ctrl.nudge_framing_body(0.0, -step_m, tel_snap)
        elif key in (ord("d"), ord("D")):
            self.station_ctrl.nudge_framing_body(0.0, +step_m, tel_snap)
        elif key == ord("["):
            self.station_ctrl.adjust_locked_heading(-yaw_step)
        elif key == ord("]"):
            self.station_ctrl.adjust_locked_heading(+yaw_step)
        elif key in (ord("n"), ord("N")):
            self.telemetry.send_gimbal_pitch(self.cfg.camera_geometry.gimbal_pitch_deg)
            logger.info("Commanded gimbal to near-nadir pitch (%.1f deg)", self.cfg.camera_geometry.gimbal_pitch_deg)
        elif key in (ord("l"), ord("L")):
            self.hud.arm_custom_line_draw()
        elif key in (ord("g"), ord("G")):
            self.telemetry.request_flight_mode("GUIDED")
        elif key == ord(" "):
            self.station_ctrl.emergency_stop()
            self.telemetry.send_stop()
        elif key in (ord("r"), ord("R")) and self.exporter is not None:
            self.exporter.toggle_recording()
        return True

    def _handle_web_command(self, action: str) -> str:
        tel = self.telemetry.get_snapshot()
        step_m = self.cfg.station_control.nudge_step_m
        yaw_step = self.cfg.station_control.yaw_step_deg

        if action == "toggle_hold":
            on = self.station_ctrl.toggle_station_hold(tel)
            if not on:
                self.telemetry.send_stop()
            return f"Station Hold {'ON' if on else 'OFF'}"
        if action == "mode_guided":
            self.telemetry.request_flight_mode("GUIDED")
            return "Requested GUIDED mode"
        if action == "mode_loiter":
            self.telemetry.request_flight_mode("LOITER")
            return "Requested LOITER mode"
        if action == "mode_rtl":
            self.telemetry.request_flight_mode("RTL")
            return "Requested RTL mode"
        if action == "nadir_gimbal":
            self.telemetry.send_gimbal_pitch(self.cfg.camera_geometry.gimbal_pitch_deg)
            return f"Gimbal pitch -> {self.cfg.camera_geometry.gimbal_pitch_deg} deg"
        if action == "nudge_fwd":
            ok = self.station_ctrl.nudge_framing_body(+step_m, 0.0, tel)
            return "Nudged Forward" if ok else "Enable Station Hold first (or leash limit)"
        if action == "nudge_back":
            ok = self.station_ctrl.nudge_framing_body(-step_m, 0.0, tel)
            return "Nudged Back" if ok else "Enable Station Hold first (or leash limit)"
        if action == "nudge_left":
            ok = self.station_ctrl.nudge_framing_body(0.0, -step_m, tel)
            return "Nudged Left" if ok else "Enable Station Hold first (or leash limit)"
        if action == "nudge_right":
            ok = self.station_ctrl.nudge_framing_body(0.0, +step_m, tel)
            return "Nudged Right" if ok else "Enable Station Hold first (or leash limit)"
        if action == "yaw_left":
            yaw = self.station_ctrl.adjust_locked_heading(-yaw_step)
            return f"Locked Yaw -> {yaw:.1f} deg"
        if action == "yaw_right":
            yaw = self.station_ctrl.adjust_locked_heading(+yaw_step)
            return f"Locked Yaw -> {yaw:.1f} deg"
        if action == "toggle_record" and self.exporter is not None:
            rec = self.exporter.toggle_recording()
            return f"Recording {'ON' if rec else 'PAUSED'}"
        if action == "estop":
            self.station_ctrl.emergency_stop()
            self.telemetry.send_stop()
            return "EMERGENCY HOVER STOP SENT"
        return f"Unknown action: {action}"
