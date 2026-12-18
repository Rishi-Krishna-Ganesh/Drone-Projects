"""Multi-class YOLO aerial vehicle detector + ByteTrack/BoT-SORT tracker with GSD speed estimation."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .config import DetectorConfig, TrackerConfig

logger = logging.getLogger(__name__)

# Canonical vehicle categories for unified traffic reporting across COCO and VisDrone models
CANONICAL_VEHICLE_CATEGORIES = ("car", "motorcycle", "bus", "truck", "van", "other_vehicle")

RAW_TO_CANONICAL_CLASS: Dict[str, str] = {
    # COCO vocabulary
    "car": "car",
    "automobile": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "bicycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    # VisDrone aerial vocabulary
    "van": "van",
    "motor": "motorcycle",
    "tricycle": "other_vehicle",
    "awning-tricycle": "other_vehicle",
    "vehicle": "other_vehicle",
}


@dataclass
class TrackedVehicle:
    """Per-frame state of a tracked vehicle."""

    track_id: int
    category: str  # Majority-voted canonical category ("car", "motorcycle", "bus", "truck", "van", "other_vehicle")
    raw_class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    center_px: Tuple[float, float]
    prev_center_px: Tuple[float, float]
    velocity_px_s: Tuple[float, float]
    speed_kmh: float
    heading_img_deg: float
    age_frames: int
    dwell_time_s: float
    is_queued: bool
    trail: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class CompletedTrajectory:
    """Full lifecycle trajectory emitted when a vehicle finishes traversing the scene."""

    track_id: int
    category: str
    first_ts: float
    last_ts: float
    points_norm: List[Tuple[float, float]]  # Normalized [(x/W, y/H), ...]
    avg_speed_kmh: float


class _VehicleTrackHistory:
    def __init__(
        self,
        track_id: int,
        category: str,
        raw_name: str,
        bbox: Tuple[float, float, float, float],
        timestamp: float,
        trail_len: int,
        ema_alpha: float,
    ) -> None:
        self.track_id = track_id
        self.class_votes: Counter[str] = Counter({category: 1})
        self.raw_class_name = raw_name
        self.bbox = bbox
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        self.center = (cx, cy)
        self.prev_center = (cx, cy)
        self.vx_px_s = 0.0
        self.vy_px_s = 0.0
        self.ema_alpha = ema_alpha
        self.first_ts = timestamp
        self.last_ts = timestamp
        self.age_frames = 1
        self.speed_samples: List[float] = []
        self.trail: Deque[Tuple[int, int]] = deque(maxlen=trail_len)
        self.trail.append((int(round(cx)), int(round(cy))))
        self.full_points_px: List[Tuple[float, float]] = [(cx, cy)]

    @property
    def majority_category(self) -> str:
        return self.class_votes.most_common(1)[0][0]

    def update(
        self,
        category: str,
        raw_name: str,
        bbox: Tuple[float, float, float, float],
        timestamp: float,
        gsd_m_per_px: float,
    ) -> float:
        self.class_votes[category] += 1
        self.raw_class_name = raw_name
        self.bbox = bbox

        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        dt = max(1e-3, timestamp - self.last_ts)

        inst_vx = (cx - self.center[0]) / dt
        inst_vy = (cy - self.center[1]) / dt
        if self.age_frames == 1:
            self.vx_px_s, self.vy_px_s = inst_vx, inst_vy
        else:
            a = self.ema_alpha
            self.vx_px_s = (1.0 - a) * self.vx_px_s + a * inst_vx
            self.vy_px_s = (1.0 - a) * self.vy_px_s + a * inst_vy

        self.prev_center = self.center
        self.center = (cx, cy)
        self.last_ts = timestamp
        self.age_frames += 1
        self.trail.append((int(round(cx)), int(round(cy))))
        if len(self.full_points_px) < 1000:
            self.full_points_px.append((cx, cy))

        speed_m_s = math.hypot(self.vx_px_s, self.vy_px_s) * gsd_m_per_px
        speed_kmh = min(180.0, speed_m_s * 3.6)
        self.speed_samples.append(speed_kmh)
        return speed_kmh


class VehicleDetectorTracker:
    """Runs YOLO vehicle detection + ByteTrack/BoT-SORT association with duplicate-free track histories."""

    def __init__(
        self,
        det_cfg: DetectorConfig,
        trk_cfg: TrackerConfig,
        queue_speed_thres_kmh: float = 5.5,
        project_root: Optional[Path] = None,
    ) -> None:
        self.det_cfg = det_cfg
        self.trk_cfg = trk_cfg
        self.queue_speed_thres_kmh = queue_speed_thres_kmh
        self.project_root = project_root or Path(__file__).resolve().parents[2]

        self._model = None
        self._device = "cpu"
        self._class_names: Dict[int, str] = {}
        self._vehicle_class_ids: List[int] = list(det_cfg.vehicle_classes) if det_cfg.vehicle_classes else []
        self._id_to_canonical: Dict[int, str] = {}

        self._histories: Dict[int, _VehicleTrackHistory] = {}
        self._completed: List[CompletedTrajectory] = []
        self._last_frame_wh: Tuple[int, int] = (1280, 720)
        self._tracker_arg = self._resolve_tracker_yaml()

    def _resolve_tracker_yaml(self) -> str:
        if self.trk_cfg.backend == "bytetrack":
            return "bytetrack.yaml"
        cand = Path(self.trk_cfg.tracker_yaml)
        if cand.exists():
            return str(cand.resolve())
        rel = self.project_root / cand
        if rel.exists():
            return str(rel.resolve())
        return "botsort.yaml"

    def load_model(self) -> None:
        if self._model is not None:
            return

        import torch
        from ultralytics import YOLO

        if self.det_cfg.device == "auto":
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.det_cfg.device

        logger.info("Loading aerial vehicle YOLO model '%s' on '%s'...", self.det_cfg.model_path, self._device)
        self._model = YOLO(self.det_cfg.model_path)

        raw_names = getattr(self._model, "names", {}) or {}
        if isinstance(raw_names, list):
            self._class_names = {i: str(n) for i, n in enumerate(raw_names)}
        else:
            self._class_names = {int(k): str(v) for k, v in raw_names.items()}

        resolved_ids: List[int] = []
        for cid, name in self._class_names.items():
            key = name.strip().lower()
            if self._vehicle_class_ids:
                if cid in self._vehicle_class_ids:
                    resolved_ids.append(cid)
                    self._id_to_canonical[cid] = RAW_TO_CANONICAL_CLASS.get(key, "other_vehicle")
            elif key in RAW_TO_CANONICAL_CLASS:
                resolved_ids.append(cid)
                self._id_to_canonical[cid] = RAW_TO_CANONICAL_CLASS[key]

        if not resolved_ids:
            # Default COCO vehicle IDs fallback: bicycle(1), car(2), motorcycle(3), bus(5), truck(7)
            resolved_ids = [2, 3, 5, 7]
            for cid in resolved_ids:
                self._id_to_canonical[cid] = RAW_TO_CANONICAL_CLASS.get(
                    self._class_names.get(cid, "car").lower(),
                    "other_vehicle",
                )

        self._vehicle_class_ids = sorted(resolved_ids)
        logger.info(
            "Vehicle detector ready: classes=%s, tracker=%s",
            {cid: self._id_to_canonical[cid] for cid in self._vehicle_class_ids},
            self.trk_cfg.backend,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        gsd_m_per_px: float,
    ) -> List[TrackedVehicle]:
        self.load_model()
        assert self._model is not None

        h_img, w_img = frame_bgr.shape[:2]
        self._last_frame_wh = (w_img, h_img)

        results = self._model.track(
            frame_bgr,
            persist=True,
            tracker=self._tracker_arg,
            conf=self.det_cfg.conf_thres,
            iou=self.det_cfg.iou_thres,
            imgsz=self.det_cfg.imgsz,
            classes=self._vehicle_class_ids,
            device=self._device,
            verbose=False,
        )

        active_vehicles: List[TrackedVehicle] = []
        seen_ids: set[int] = set()

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            if boxes.id is not None:
                xyxys = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                ids = boxes.id.cpu().numpy().astype(int)

                for box, conf, cid_raw, tid_raw in zip(xyxys, confs, clss, ids):
                    tid = int(tid_raw)
                    cid = int(cid_raw)
                    seen_ids.add(tid)

                    raw_name = self._class_names.get(cid, "vehicle")
                    canon = self._id_to_canonical.get(cid, "other_vehicle")
                    xyxy = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))

                    if tid in self._histories:
                        hist = self._histories[tid]
                        speed_kmh = hist.update(canon, raw_name, xyxy, timestamp, gsd_m_per_px)
                    else:
                        hist = _VehicleTrackHistory(
                            tid,
                            canon,
                            raw_name,
                            xyxy,
                            timestamp,
                            self.trk_cfg.trail_length,
                            self.trk_cfg.velocity_ema_alpha,
                        )
                        self._histories[tid] = hist
                        speed_kmh = 0.0

                    hdg_deg = math.degrees(math.atan2(hist.vy_px_s, hist.vx_px_s)) % 360.0
                    dwell_s = max(0.0, timestamp - hist.first_ts)
                    is_queued = (hist.age_frames >= 3) and (speed_kmh <= self.queue_speed_thres_kmh)

                    active_vehicles.append(
                        TrackedVehicle(
                            track_id=tid,
                            category=hist.majority_category,
                            raw_class_name=raw_name,
                            confidence=float(conf),
                            bbox_xyxy=xyxy,
                            center_px=hist.center,
                            prev_center_px=hist.prev_center,
                            velocity_px_s=(hist.vx_px_s, hist.vy_px_s),
                            speed_kmh=speed_kmh,
                            heading_img_deg=hdg_deg,
                            age_frames=hist.age_frames,
                            dwell_time_s=dwell_s,
                            is_queued=is_queued,
                            trail=list(hist.trail),
                        )
                    )

        # Retire stale tracks into completed trajectories for turning/clustering analytics
        stale_ids = [
            tid
            for tid, hist in self._histories.items()
            if tid not in seen_ids and (timestamp - hist.last_ts) > self.trk_cfg.stale_track_timeout_s
        ]
        for tid in stale_ids:
            self._finalize_history(self._histories.pop(tid))

        active_vehicles.sort(key=lambda v: v.track_id)
        return active_vehicles

    def flush_all_remaining_trajectories(self) -> List[CompletedTrajectory]:
        """Finalize any still-open tracks at end-of-stream so reports capture all turning movements."""
        for tid in list(self._histories.keys()):
            self._finalize_history(self._histories.pop(tid))
        return self.pop_completed_trajectories()

    def _finalize_history(self, hist: _VehicleTrackHistory) -> None:
        if len(hist.full_points_px) < 5:
            return
        w, h = max(1, self._last_frame_wh[0]), max(1, self._last_frame_wh[1])
        pts_norm = [(px / w, py / h) for px, py in hist.full_points_px]
        avg_spd = float(np.mean(hist.speed_samples)) if hist.speed_samples else 0.0
        self._completed.append(
            CompletedTrajectory(
                track_id=hist.track_id,
                category=hist.majority_category,
                first_ts=hist.first_ts,
                last_ts=hist.last_ts,
                points_norm=pts_norm,
                avg_speed_kmh=avg_spd,
            )
        )

    def pop_completed_trajectories(self) -> List[CompletedTrajectory]:
        items = list(self._completed)
        self._completed.clear()
        return items
