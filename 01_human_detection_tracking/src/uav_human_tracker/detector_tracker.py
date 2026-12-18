"""Ultralytics YOLO human detector + BoT-SORT / DeepSORT-Kalman multi-object tracking & Re-ID."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DetectorConfig, TrackerConfig
from .kalman_reid import (
    DeepSortKalmanTracker,
     RawDetection,
    TrackedPerson,
    _InternalKalmanTrack,
    _build_tracked_person_from_internal,
    compute_appearance_embedding,
    cosine_similarity,
)

logger = logging.getLogger(__name__)

# Class names treated as human targets across COCO ("person") and VisDrone ("pedestrian", "people")
HUMAN_CLASS_KEYWORDS = {"person", "pedestrian", "people", "human"}


class HumanDetectorTracker:
    """Runs YOLO person detection + BoT-SORT / ByteTrack / DeepSORT-Kalman tracking on each frame.

    Features:
      - Automatic class resolution for COCO (`person`) and VisDrone (`pedestrian`, `people`) models
      - Smooth 2D image-space Kalman motion estimation (`vx, vy` in px/s) for every tracked ID
      - Appearance embedding bank for locked-target re-identification after temporary occlusion
      - Bounded Kalman coasting prediction when a locked target is momentarily occluded
    """

    def __init__(
        self,
        det_cfg: DetectorConfig,
        trk_cfg: TrackerConfig,
        project_root: Optional[Path] = None,
    ) -> None:
        self.det_cfg = det_cfg
        self.trk_cfg = trk_cfg
        self.project_root = project_root or Path(__file__).resolve().parents[2]

        self._model = None
        self._device: str = "cpu"
        self._person_class_ids: List[int] = list(det_cfg.person_classes) if det_cfg.person_classes else []
        self._class_names: Dict[int, str] = {}

        # Per-ID Kalman & trail bank when using Ultralytics native BoT-SORT / ByteTrack
        self._kalman_bank: Dict[int, _InternalKalmanTrack] = {}
        self._deepsort: Optional[DeepSortKalmanTracker] = None
        if trk_cfg.backend == "deepsort_kalman":
            self._deepsort = DeepSortKalmanTracker(
                max_age_frames=trk_cfg.max_age_frames,
                min_hits=trk_cfg.min_hits,
                iou_threshold=trk_cfg.iou_threshold,
                trail_length=trk_cfg.trail_length,
                process_noise=trk_cfg.kalman_process_noise,
                measurement_noise=trk_cfg.kalman_measurement_noise,
            )

        self._tracker_yaml_arg: str = self._resolve_tracker_yaml()

    def _resolve_tracker_yaml(self) -> str:
        if self.trk_cfg.backend == "bytetrack":
            return "bytetrack.yaml"
        candidate = Path(self.trk_cfg.tracker_yaml)
        if candidate.exists():
            return str(candidate.resolve())
        rel = self.project_root / candidate
        if rel.exists():
            return str(rel.resolve())
        return "botsort.yaml"

    def load_model(self) -> None:
        """Lazy-load Ultralytics YOLO weights and resolve compute device & human class IDs."""
        if self._model is not None:
            return

        import torch
        from ultralytics import YOLO

        if self.det_cfg.device == "auto":
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.det_cfg.device

        logger.info("Loading YOLO model '%s' on device '%s'...", self.det_cfg.model_path, self._device)
        self._model = YOLO(self.det_cfg.model_path)

        raw_names = getattr(self._model, "names", {}) or {}
        if isinstance(raw_names, list):
            self._class_names = {i: str(n) for i, n in enumerate(raw_names)}
        else:
            self._class_names = {int(k): str(v) for k, v in raw_names.items()}

        if not self._person_class_ids:
            matched = [
                cid
                for cid, name in self._class_names.items()
                if name.strip().lower() in HUMAN_CLASS_KEYWORDS
            ]
            self._person_class_ids = matched if matched else [0]

        logger.info(
            "Detector ready: human classes=%s (%s), tracker=%s",
            self._person_class_ids,
            [self._class_names.get(i, str(i)) for i in self._person_class_ids],
            self.trk_cfg.backend,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
    ) -> List[TrackedPerson]:
        """Detect and track humans in a single BGR video frame."""
        self.load_model()
        assert self._model is not None

        h_img, w_img = frame_bgr.shape[:2]

        if self.trk_cfg.backend == "detect_only":
            return self._process_detect_only(frame_bgr, (h_img, w_img), timestamp)
        if self.trk_cfg.backend == "deepsort_kalman":
            return self._process_with_deepsort(frame_bgr, (h_img, w_img), timestamp)
        return self._process_with_ultralytics_tracker(frame_bgr, (h_img, w_img), timestamp)

    def _process_detect_only(
        self,
        frame_bgr: np.ndarray,
        frame_shape: Tuple[int, int],
        timestamp: float,
    ) -> List[TrackedPerson]:
        assert self._model is not None
        h_img, w_img = frame_shape
        half_w = max(1.0, 0.5 * w_img)
        half_h = max(1.0, 0.5 * h_img)

        results = self._model.predict(
            frame_bgr,
            conf=self.det_cfg.conf_thres,
            iou=self.det_cfg.iou_thres,
            imgsz=self.det_cfg.imgsz,
            classes=self._person_class_ids,
            device=self._device,
            verbose=False,
        )
        outputs: List[TrackedPerson] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            for idx, (box, conf, cid) in enumerate(zip(boxes_xyxy, confs, clss), start=1):
                xyxy = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                cx = 0.5 * (xyxy[0] + xyxy[2])
                cy = 0.5 * (xyxy[1] + xyxy[3])
                outputs.append(
                    TrackedPerson(
                        track_id=idx,
                        bbox_xyxy=xyxy,
                        smoothed_bbox_xyxy=xyxy,
                        confidence=float(conf),
                        class_id=int(cid),
                        class_name=self._class_names.get(int(cid), "person"),
                        center_px=(cx, cy),
                        bottom_center_px=(cx, xyxy[3]),
                        velocity_px_s=(0.0, 0.0),
                        norm_error_xy=((cx - half_w) / half_w, (cy - half_h) / half_h),
                        norm_velocity_xy=(0.0, 0.0),
                        age_frames=1,
                        time_since_update_s=0.0,
                        is_coasting=False,
                        trail=[],
                        embedding=None,
                    )
                )
        return outputs

    def _process_with_deepsort(
        self,
        frame_bgr: np.ndarray,
        frame_shape: Tuple[int, int],
        timestamp: float,
    ) -> List[TrackedPerson]:
        assert self._model is not None and self._deepsort is not None
        results = self._model.predict(
            frame_bgr,
            conf=self.det_cfg.conf_thres,
            iou=self.det_cfg.iou_thres,
            imgsz=self.det_cfg.imgsz,
            classes=self._person_class_ids,
            device=self._device,
            verbose=False,
        )
        raw_dets: List[RawDetection] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            for box, conf, cid in zip(boxes_xyxy, confs, clss):
                xyxy = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                emb = compute_appearance_embedding(frame_bgr, xyxy)
                raw_dets.append(
                    RawDetection(
                        bbox_xyxy=xyxy,
                        confidence=float(conf),
                        class_id=int(cid),
                        class_name=self._class_names.get(int(cid), "person"),
                        embedding=emb,
                    )
                )

        tracks = self._deepsort.update(raw_dets, frame_shape, timestamp)
        # Sync internal bank reference for coasting queries
        self._kalman_bank = dict(self._deepsort._tracks)
        return tracks

    def _process_with_ultralytics_tracker(
        self,
        frame_bgr: np.ndarray,
        frame_shape: Tuple[int, int],
        timestamp: float,
    ) -> List[TrackedPerson]:
        assert self._model is not None
        h_img, w_img = frame_shape

        results = self._model.track(
            frame_bgr,
            persist=True,
            tracker=self._tracker_yaml_arg,
            conf=self.det_cfg.conf_thres,
            iou=self.det_cfg.iou_thres,
            imgsz=self.det_cfg.imgsz,
            classes=self._person_class_ids,
            device=self._device,
            verbose=False,
        )

        # Advance Kalman predictions for existing bank entries
        seen_ids: set[int] = set()
        active_outputs: List[TrackedPerson] = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            boxes_xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

            if ids is not None:
                for box, conf, cid, tid_raw in zip(boxes_xyxy, confs, clss, ids):
                    tid = int(tid_raw)
                    seen_ids.add(tid)
                    xyxy = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    emb = compute_appearance_embedding(frame_bgr, xyxy) if self.trk_cfg.enable_reid_recovery else None
                    det = RawDetection(
                        bbox_xyxy=xyxy,
                        confidence=float(conf),
                        class_id=int(cid),
                        class_name=self._class_names.get(int(cid), "person"),
                        embedding=emb,
                    )

                    if tid in self._kalman_bank:
                        trk = self._kalman_bank[tid]
                        trk.predict(timestamp)
                        trk.update(det, timestamp)
                    else:
                        trk = _InternalKalmanTrack(
                            tid,
                            det,
                            timestamp,
                            self.trk_cfg.trail_length,
                            self.trk_cfg.kalman_process_noise,
                            self.trk_cfg.kalman_measurement_noise,
                        )
                        self._kalman_bank[tid] = trk

                    active_outputs.append(_build_tracked_person_from_internal(trk, w_img, h_img, timestamp))

        # Predict unseen tracks & prune expired ones
        expired: List[int] = []
        for tid, trk in self._kalman_bank.items():
            if tid not in seen_ids:
                trk.predict(timestamp)
                if trk.missed_frames > self.trk_cfg.max_age_frames:
                    expired.append(tid)
        for tid in expired:
            del self._kalman_bank[tid]

        active_outputs.sort(key=lambda p: p.track_id)
        return active_outputs

    def predict_coasting_track(
        self,
        track_id: int,
        frame_shape: Tuple[int, int],
        timestamp: float,
    ) -> Optional[TrackedPerson]:
        """Return Kalman-predicted coasting state for a temporarily occluded locked target."""
        trk = self._kalman_bank.get(track_id)
        if trk is None:
            return None
        h_img, w_img = frame_shape[:2]
        return _build_tracked_person_from_internal(trk, w_img, h_img, timestamp)

    def try_reidentify_target(
        self,
        lost_embedding: Optional[np.ndarray],
        last_center_px: Tuple[float, float],
        candidates: Sequence[TrackedPerson],
        frame_shape: Tuple[int, int],
        exclude_old_id: int,
    ) -> Optional[TrackedPerson]:
        """Attempt appearance + proximity re-acquisition of a recently lost locked person."""
        if not self.trk_cfg.enable_reid_recovery or lost_embedding is None or not candidates:
            return None

        h_img, w_img = frame_shape[:2]
        diag = max(1.0, math.hypot(w_img, h_img))

        best_cand: Optional[TrackedPerson] = None
        best_score = -1.0

        for cand in candidates:
            if cand.track_id == exclude_old_id or cand.embedding is None:
                continue
            sim = cosine_similarity(lost_embedding, cand.embedding)
            if sim < self.trk_cfg.reid_similarity_thres:
                continue
            dist_norm = math.hypot(
                cand.center_px[0] - last_center_px[0],
                cand.center_px[1] - last_center_px[1],
            ) / diag
            if dist_norm > 0.40:
                continue
            score = 0.80 * sim + 0.20 * (1.0 - dist_norm)
            if score > best_score:
                best_score = score
                best_cand = cand

        return best_cand
