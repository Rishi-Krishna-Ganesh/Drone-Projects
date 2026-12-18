"""2D image-space Kalman motion filtering, appearance Re-ID descriptors, and DeepSORT-style association."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def bbox_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU matrix between (N, 4) and (M, 4) [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(1.0, (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))
    area_b = np.maximum(1.0, (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.maximum(1e-6, union)).astype(np.float32)


def compute_appearance_embedding(
    frame_bgr: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
) -> Optional[np.ndarray]:
    """Compute a fast, illumination-resilient spatial HSV appearance descriptor for Re-ID.

    Splits the cropped person box into upper-body (shirt/torso) and lower-body (legs)
    regions and concatenates L2-normalized Hue-Saturation + Value histograms.
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, min(w_img - 1, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(h_img - 1, int(round(bbox_xyxy[1]))))
    x2 = max(x1 + 1, min(w_img, int(round(bbox_xyxy[2]))))
    y2 = max(y1 + 1, min(h_img, int(round(bbox_xyxy[3]))))

    if (x2 - x1) < 6 or (y2 - y1) < 10:
        return None

    crop = frame_bgr[y1:y2, x1:x2]
    # Center-crop slightly horizontally (15% margin) to suppress background clutter
    cw = crop.shape[1]
    if cw >= 12:
        margin = max(1, int(0.15 * cw))
        crop = crop[:, margin : cw - margin]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mid_y = max(1, hsv.shape[0] // 2)
    halves = [hsv[:mid_y, :], hsv[mid_y:, :]]

    feats: list[np.ndarray] = []
    for part in halves:
        if part.size == 0:
            feats.append(np.zeros(16 * 8 + 8, dtype=np.float32))
            continue
        hist_hs = cv2.calcHist([part], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
        hist_v = cv2.calcHist([part], [2], None, [8], [0, 256]).flatten()
        vec = np.concatenate([hist_hs, hist_v]).astype(np.float32)
        vec /= float(np.linalg.norm(vec) + 1e-6)
        feats.append(vec)

    emb = np.concatenate(feats).astype(np.float32)
    norm = float(np.linalg.norm(emb))
    if norm < 1e-6:
        return None
    return emb / norm


def cosine_similarity(emb_a: Optional[np.ndarray], emb_b: Optional[np.ndarray]) -> float:
    """Cosine similarity in [-1, 1] between two L2-normalized embeddings."""
    if emb_a is None or emb_b is None:
        return 0.0
    return float(np.dot(emb_a, emb_b))


class ImageTargetKalmanFilter:
    """Constant-velocity 2D image-space Kalman filter.

    State vector x = [cx, cy, w, h, vx, vy, vw, vh]^T where velocities are in pixels/second.
    """

    def __init__(
        self,
        bbox_xyxy: Tuple[float, float, float, float],
        process_noise: float = 0.03,
        measurement_noise: float = 0.15,
    ) -> None:
        x1, y1, x2, y2 = bbox_xyxy
        w = max(4.0, float(x2 - x1))
        h = max(4.0, float(y2 - y1))
        cx = float(x1) + 0.5 * w
        cy = float(y1) + 0.5 * h

        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 36.0, 36.0, 400.0, 400.0, 100.0, 100.0]).astype(np.float64)
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        self.q_scale = float(process_noise)
        self.r_scale = float(measurement_noise)

    def predict(self, dt: float) -> Tuple[float, float, float, float]:
        dt = max(1e-3, min(1.0, float(dt)))
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt

        scale = max(20.0, 0.5 * (self.x[2] + self.x[3]))
        pos_q = (self.q_scale * scale) ** 2 * dt
        vel_q = (4.0 * self.q_scale * scale) ** 2 * dt
        Q = np.diag([pos_q, pos_q, pos_q * 0.5, pos_q * 0.5, vel_q, vel_q, vel_q * 0.25, vel_q * 0.25])

        self.x = F @ self.x
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        self.P = F @ self.P @ F.T + Q
        return self.bbox_xyxy

    def update(self, bbox_xyxy: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        w = max(4.0, float(x2 - x1))
        h = max(4.0, float(y2 - y1))
        cx = float(x1) + 0.5 * w
        cy = float(y1) + 0.5 * h
        z = np.array([cx, cy, w, h], dtype=np.float64)

        scale = max(15.0, 0.5 * (w + h))
        r_pos = (self.r_scale * scale) ** 2
        R = np.diag([r_pos, r_pos, r_pos * 1.5, r_pos * 1.5])

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return self.bbox_xyxy

    @property
    def center(self) -> Tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity_px_s(self) -> Tuple[float, float]:
        return float(self.x[4]), float(self.x[5])

    @property
    def bbox_xyxy(self) -> Tuple[float, float, float, float]:
        cx, cy, w, h = float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


@dataclass
class RawDetection:
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str = "person"
    embedding: Optional[np.ndarray] = None


@dataclass
class TrackedPerson:
    """Unified person track representation output by any tracking backend."""

    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]  # Raw or Kalman-smoothed [x1, y1, x2, y2]
    smoothed_bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    class_name: str = "person"
    center_px: Tuple[float, float] = (0.0, 0.0)
    bottom_center_px: Tuple[float, float] = (0.0, 0.0)
    velocity_px_s: Tuple[float, float] = (0.0, 0.0)
    norm_error_xy: Tuple[float, float] = (0.0, 0.0)  # Normalized offset from image center in [-1, 1]
    norm_velocity_xy: Tuple[float, float] = (0.0, 0.0)  # Normalized velocity (1/s)
    age_frames: int = 1
    time_since_update_s: float = 0.0
    is_coasting: bool = False
    trail: List[Tuple[int, int]] = field(default_factory=list)
    embedding: Optional[np.ndarray] = field(default=None, repr=False)


class _InternalKalmanTrack:
    def __init__(
        self,
        track_id: int,
        det: RawDetection,
        timestamp: float,
        trail_length: int,
        q_noise: float,
        r_noise: float,
    ) -> None:
        self.track_id = track_id
        self.kf = ImageTargetKalmanFilter(det.bbox_xyxy, q_noise, r_noise)
        self.raw_bbox = det.bbox_xyxy
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.embedding = det.embedding
        self.hits = 1
        self.age_frames = 1
        self.missed_frames = 0
        self.last_seen_ts = timestamp
        self.last_predict_ts = timestamp
        self.trail: Deque[Tuple[int, int]] = deque(maxlen=trail_length)
        cx, cy = self.kf.center
        self.trail.append((int(round(cx)), int(round(cy))))

    def predict(self, timestamp: float) -> Tuple[float, float, float, float]:
        dt = max(1e-3, timestamp - self.last_predict_ts)
        self.last_predict_ts = timestamp
        self.age_frames += 1
        self.missed_frames += 1
        return self.kf.predict(dt)

    def update(self, det: RawDetection, timestamp: float) -> None:
        self.kf.update(det.bbox_xyxy)
        self.raw_bbox = det.bbox_xyxy
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.hits += 1
        self.missed_frames = 0
        self.last_seen_ts = timestamp
        if det.embedding is not None:
            if self.embedding is None:
                self.embedding = det.embedding
            else:
                blended = 0.82 * self.embedding + 0.18 * det.embedding
                norm = float(np.linalg.norm(blended))
                if norm > 1e-6:
                    self.embedding = (blended / norm).astype(np.float32)
        cx, cy = self.kf.center
        self.trail.append((int(round(cx)), int(round(cy))))


class DeepSortKalmanTracker:
    """Kalman + Appearance Re-ID + IoU Hungarian multi-object tracker (SORT/DeepSORT paradigm)."""

    def __init__(
        self,
        max_age_frames: int = 45,
        min_hits: int = 2,
        iou_threshold: float = 0.22,
        reid_weight: float = 0.35,
        trail_length: int = 60,
        process_noise: float = 0.03,
        measurement_noise: float = 0.15,
    ) -> None:
        self.max_age_frames = max_age_frames
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.reid_weight = reid_weight
        self.trail_length = trail_length
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self._next_id = 1
        self._tracks: Dict[int, _InternalKalmanTrack] = {}
        self._frame_count = 0

    def update(
        self,
        detections: Sequence[RawDetection],
        frame_shape: Tuple[int, int],
        timestamp: float,
    ) -> List[TrackedPerson]:
        self._frame_count += 1
        h_img, w_img = frame_shape[:2]
        diag = math.hypot(w_img, h_img) if (w_img > 0 and h_img > 0) else 1000.0

        track_list = list(self._tracks.values())
        pred_boxes = np.array([trk.predict(timestamp) for trk in track_list], dtype=np.float32) if track_list else np.zeros((0, 4), dtype=np.float32)
        det_boxes = np.array([d.bbox_xyxy for d in detections], dtype=np.float32) if detections else np.zeros((0, 4), dtype=np.float32)

        matched_trk_indices: set[int] = set()
        matched_det_indices: set[int] = set()

        if len(track_list) > 0 and len(detections) > 0:
            ious = bbox_iou_matrix(pred_boxes, det_boxes)
            cost = np.full((len(track_list), len(detections)), 1e4, dtype=np.float32)

            for ti, trk in enumerate(track_list):
                tcx, tcy = trk.kf.center
                for di, det in enumerate(detections):
                    dcx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
                    dcy = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
                    norm_dist = math.hypot(tcx - dcx, tcy - dcy) / max(1.0, diag)

                    # Spatial gate: reject impossible jumps across >22% of frame diagonal
                    if ious[ti, di] < 0.02 and norm_dist > 0.22:
                        continue

                    iou_cost = 1.0 - float(ious[ti, di])
                    sim = cosine_similarity(trk.embedding, det.embedding)
                    app_cost = 1.0 - max(0.0, sim)
                    combined = (1.0 - self.reid_weight) * (0.7 * iou_cost + 0.3 * min(1.0, norm_dist * 4.0)) + self.reid_weight * app_cost
                    cost[ti, di] = combined

            row_ind, col_ind = linear_sum_assignment(cost)
            max_accept_cost = 1.0 - self.iou_threshold + 0.22
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] <= max_accept_cost:
                    track_list[r].update(detections[c], timestamp)
                    matched_trk_indices.add(r)
                    matched_det_indices.add(c)

        # Initialize new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di not in matched_det_indices:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _InternalKalmanTrack(
                    tid,
                    det,
                    timestamp,
                    self.trail_length,
                    self.process_noise,
                    self.measurement_noise,
                )

        # Prune stale tracks and build output list
        dead_ids = [tid for tid, trk in self._tracks.items() if trk.missed_frames > self.max_age_frames]
        for tid in dead_ids:
            del self._tracks[tid]

        outputs: List[TrackedPerson] = []
        for trk in self._tracks.values():
            confirmed = (trk.hits >= self.min_hits) or (self._frame_count <= self.min_hits)
            if not confirmed:
                continue
            if trk.missed_frames > 0:
                continue  # Active visible detections; controller handles locked-target coasting cleanly
            outputs.append(_build_tracked_person_from_internal(trk, w_img, h_img, timestamp))

        outputs.sort(key=lambda p: p.track_id)
        return outputs


import math  # kept top-level accessible


def _build_tracked_person_from_internal(
    trk: _InternalKalmanTrack,
    w_img: int,
    h_img: int,
    timestamp: float,
) -> TrackedPerson:
    sm_box = trk.kf.bbox_xyxy
    cx, cy = trk.kf.center
    vx, vy = trk.kf.velocity_px_s
    bottom_y = sm_box[3]

    half_w = max(1.0, 0.5 * w_img)
    half_h = max(1.0, 0.5 * h_img)
    err_x = (cx - half_w) / half_w
    err_y = (cy - half_h) / half_h
    nvx = vx / half_w
    nvy = vy / half_h

    return TrackedPerson(
        track_id=trk.track_id,
        bbox_xyxy=trk.raw_bbox,
        smoothed_bbox_xyxy=sm_box,
        confidence=trk.confidence,
        class_id=trk.class_id,
        class_name=trk.class_name,
        center_px=(cx, cy),
        bottom_center_px=(cx, bottom_y),
        velocity_px_s=(vx, vy),
        norm_error_xy=(err_x, err_y),
        norm_velocity_xy=(nvx, nvy),
        age_frames=trk.age_frames,
        time_since_update_s=max(0.0, timestamp - trk.last_seen_ts),
        is_coasting=trk.missed_frames > 0,
        trail=list(trk.trail),
        embedding=trk.embedding,
    )
