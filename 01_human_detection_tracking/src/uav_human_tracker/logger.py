"""Mission deliverables logger: annotated MP4 recording, GPS-tagged observation CSV, track history JSON, and alerts JSONL."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .alerts import AlertEvent
from .ardupilot_mavlink import TelemetrySnapshot
from .config import OutputConfig
from .controller import ControlDecision
from .geo_estimator import GroundEstimate
from .kalman_reid import TrackedPerson

logger = logging.getLogger(__name__)

CSV_COLUMNS = [
    "frame_idx",
    "timestamp_utc",
    "track_id",
    "is_locked_target",
    "is_coasting",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "center_x_px",
    "center_y_px",
    "vel_x_px_s",
    "vel_y_px_s",
    "norm_err_x",
    "norm_err_y",
    "uav_connected",
    "uav_mode",
    "uav_armed",
    "uav_lat",
    "uav_lon",
    "uav_alt_rel_m",
    "uav_alt_msl_m",
    "uav_roll_deg",
    "uav_pitch_deg",
    "uav_yaw_deg",
    "uav_gps_fix",
    "uav_gps_sats",
    "geo_valid",
    "est_target_lat",
    "est_target_lon",
    "ground_north_m",
    "ground_east_m",
    "horiz_dist_m",
    "slant_range_m",
    "bearing_deg",
    "follow_enabled",
    "control_mode",
    "cmd_active",
    "inhibit_reason",
    "cmd_yaw_rate_deg_s",
    "cmd_vx_m_s",
    "cmd_vy_m_s",
    "excursion_m",
]


class MissionLogger:
    """Persists annotated video, GPS-tagged CSV observations, track history JSON, and operator alerts."""

    def __init__(
        self,
        config: OutputConfig,
        frame_width: int,
        frame_height: int,
        fps: float,
    ) -> None:
        self.cfg = config
        self.width = frame_width
        self.height = frame_height
        self.fps = max(1.0, min(120.0, fps))

        stamp = config.session_name or datetime.now().strftime("mission_%Y%m%d_%H%M%S")
        self.session_dir = Path(config.output_dir) / stamp
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.video_path: Optional[Path] = None
        self._video_writer: Optional[cv2.VideoWriter] = None

        self.csv_path: Optional[Path] = None
        self._csv_file = None
        self._csv_writer: Optional[csv.writer] = None

        self.alerts_path = self.session_dir / "alerts.jsonl"
        self.tracks_json_path = self.session_dir / "track_history.json"

        self._track_summaries: Dict[int, Dict[str, Any]] = {}
        self.recording_enabled = bool(config.record_video)

        if self.recording_enabled:
            self._init_video_writer()
        if config.log_observations_csv:
            self._init_csv_writer()

        logger.info("Mission artifacts directory: %s", self.session_dir.resolve())

    def _init_video_writer(self) -> None:
        mp4_path = self.session_dir / "annotated_recording.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mp4_path), fourcc, self.fps, (self.width, self.height))
        if writer.isOpened():
            self._video_writer = writer
            self.video_path = mp4_path
            return

        avi_path = self.session_dir / "annotated_recording.avi"
        fourcc_avi = cv2.VideoWriter_fourcc(*"XVID")
        writer_avi = cv2.VideoWriter(str(avi_path), fourcc_avi, self.fps, (self.width, self.height))
        if writer_avi.isOpened():
            self._video_writer = writer_avi
            self.video_path = avi_path
        else:
            logger.error("Could not initialize OpenCV VideoWriter in %s", self.session_dir)

    def _init_csv_writer(self) -> None:
        self.csv_path = self.session_dir / "gps_observations.csv"
        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(CSV_COLUMNS)

    def toggle_recording(self) -> bool:
        self.recording_enabled = not self.recording_enabled
        if self.recording_enabled and self._video_writer is None:
            self._init_video_writer()
        return self.recording_enabled

    def log_frame(
        self,
        frame_idx: int,
        timestamp: float,
        annotated_frame: np.ndarray,
        tracks: Sequence[TrackedPerson],
        geo_by_id: Dict[int, GroundEstimate],
        locked_target: Optional[TrackedPerson],
        locked_geo: GroundEstimate,
        telemetry: TelemetrySnapshot,
        control: ControlDecision,
        new_alerts: Sequence[AlertEvent],
    ) -> None:
        iso_utc = datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(timespec="milliseconds")

        # 1. Write annotated video frame
        if self.recording_enabled and self._video_writer is not None:
            if annotated_frame.shape[1] != self.width or annotated_frame.shape[0] != self.height:
                resized = cv2.resize(annotated_frame, (self.width, self.height))
                self._video_writer.write(resized)
            else:
                self._video_writer.write(annotated_frame)

        # 2. Write new alerts to JSONL
        if new_alerts:
            with self.alerts_path.open("a", encoding="utf-8") as af:
                for evt in new_alerts:
                    af.write(
                        json.dumps(
                            {
                                "timestamp_utc": evt.iso_utc,
                                "level": evt.level,
                                "code": evt.code,
                                "message": evt.message,
                            }
                        )
                        + "\n"
                    )

        # Build full list of observed tracks (include coasting locked target if not in active list)
        obs_list: List[Tuple[TrackedPerson, GroundEstimate]] = [
            (t, geo_by_id.get(t.track_id, GroundEstimate(valid=False))) for t in tracks
        ]
        if locked_target is not None and all(t.track_id != locked_target.track_id for t in tracks):
            obs_list.append((locked_target, locked_geo))

        locked_id = locked_target.track_id if locked_target is not None else None

        # 3. Write GPS-tagged CSV rows & accumulate track history
        for trk, geo in obs_list:
            is_locked = trk.track_id == locked_id
            x1, y1, x2, y2 = trk.smoothed_bbox_xyxy
            cx, cy = trk.center_px
            vx, vy = trk.velocity_px_s
            ex, ey = trk.norm_error_xy

            if self._csv_writer is not None:
                self._csv_writer.writerow(
                    [
                        frame_idx,
                        iso_utc,
                        trk.track_id,
                        int(is_locked),
                        int(trk.is_coasting),
                        f"{trk.confidence:.3f}",
                        f"{x1:.1f}",
                        f"{y1:.1f}",
                        f"{x2:.1f}",
                        f"{y2:.1f}",
                        f"{cx:.1f}",
                        f"{cy:.1f}",
                        f"{vx:.2f}",
                        f"{vy:.2f}",
                        f"{ex:.4f}",
                        f"{ey:.4f}",
                        int(telemetry.connected),
                        telemetry.flight_mode,
                        int(telemetry.armed),
                        f"{telemetry.lat:.7f}",
                        f"{telemetry.lon:.7f}",
                        f"{telemetry.alt_rel_m:.2f}",
                        f"{telemetry.alt_msl_m:.2f}",
                        f"{telemetry.roll_deg:.2f}",
                        f"{telemetry.pitch_deg:.2f}",
                        f"{telemetry.yaw_deg:.2f}",
                        telemetry.gps_fix_type,
                        telemetry.satellites_visible,
                        int(geo.valid),
                        f"{geo.target_lat:.7f}" if geo.target_lat is not None else "",
                        f"{geo.target_lon:.7f}" if geo.target_lon is not None else "",
                        f"{geo.north_offset_m:.2f}" if geo.valid else "",
                        f"{geo.east_offset_m:.2f}" if geo.valid else "",
                        f"{geo.horizontal_distance_m:.2f}" if geo.valid else "",
                        f"{geo.slant_range_m:.2f}" if geo.valid else "",
                        f"{geo.bearing_deg:.1f}" if geo.valid else "",
                        int(control.follow_enabled),
                        control.control_mode,
                        int(control.command_active),
                        control.inhibit_reason,
                        f"{control.yaw_rate_deg_s:.2f}",
                        f"{control.vx_forward_m_s:.2f}",
                        f"{control.vy_right_m_s:.2f}",
                        f"{control.excursion_from_engage_m:.2f}",
                    ]
                )

            if self.cfg.log_tracks_json:
                self._update_track_history(trk, geo, iso_utc, frame_idx, is_locked)

    def _update_track_history(
        self,
        trk: TrackedPerson,
        geo: GroundEstimate,
        iso_utc: str,
        frame_idx: int,
        is_locked: bool,
    ) -> None:
        entry = self._track_summaries.get(trk.track_id)
        if entry is None:
            entry = {
                "track_id": trk.track_id,
                "class_name": trk.class_name,
                "first_seen_utc": iso_utc,
                "last_seen_utc": iso_utc,
                "first_frame": frame_idx,
                "last_frame": frame_idx,
                "observed_frames": 0,
                "max_confidence": 0.0,
                "was_locked_target": False,
                "image_path_px": [],
                "gps_observations": [],
            }
            self._track_summaries[trk.track_id] = entry

        entry["last_seen_utc"] = iso_utc
        entry["last_frame"] = frame_idx
        entry["observed_frames"] += 1
        entry["max_confidence"] = max(entry["max_confidence"], round(float(trk.confidence), 4))
        if is_locked:
            entry["was_locked_target"] = True

        # Subsample dense path arrays cleanly (keep up to 600 points per track)
        img_pts = entry["image_path_px"]
        if len(img_pts) < 600:
            img_pts.append([round(trk.center_px[0], 1), round(trk.center_px[1], 1)])

        if geo.valid and geo.target_lat is not None and geo.target_lon is not None:
            gps_pts = entry["gps_observations"]
            if len(gps_pts) < 600:
                gps_pts.append(
                    {
                        "utc": iso_utc,
                        "lat": round(geo.target_lat, 7),
                        "lon": round(geo.target_lon, 7),
                        "slant_range_m": round(geo.slant_range_m, 2),
                    }
                )

    def close(self) -> None:
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None

        if self.cfg.log_tracks_json:
            payload = {
                "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "total_unique_tracks": len(self._track_summaries),
                "tracks": list(self._track_summaries.values()),
            }
            with self.tracks_json_path.open("w", encoding="utf-8") as jf:
                json.dump(payload, jf, indent=2)
            logger.info("Saved track history JSON (%d tracks) -> %s", len(self._track_summaries), self.tracks_json_path)
