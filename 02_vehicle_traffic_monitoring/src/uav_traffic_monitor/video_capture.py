"""Video ingestion for live UAV cameras/RTSP streams, recorded aerial footage, and synthetic intersection sim."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import VideoConfig

logger = logging.getLogger(__name__)


@dataclass
class _SimVehicleAgent:
    kind: str  # "car", "bus", "truck"
    waypoints: List[Tuple[float, float]]
    speed_px_s: float
    phase_offset_s: float
    body_bgr: Tuple[int, int, int]
    pause_window: Optional[Tuple[float, float]] = None  # Fractional progress [p1, p2] where vehicle queues briefly


class SyntheticIntersectionStream:
    """Renders a 4-way road intersection with multi-class moving, turning, and queuing vehicles."""

    def __init__(self, width: int = 1280, height: int = 720, fps: float = 30.0) -> None:
        self.width = width
        self.height = height
        self.fps = max(1.0, fps)
        self.frame_idx = 0
        self._bg = self._build_intersection_background()
        self._bus_sprite = self._try_load_ultralytics_bus_crop()
        self._agents = self._create_agents()

    def _build_intersection_background(self) -> np.ndarray:
        w, h = self.width, self.height
        canvas = np.full((h, w, 3), (54, 78, 56), dtype=np.uint8)

        # Sidewalk & asphalt corridors
        ew_y1, ew_y2 = int(0.32 * h), int(0.68 * h)
        ns_x1, ns_x2 = int(0.35 * w), int(0.65 * w)

        cv2.rectangle(canvas, (0, ew_y1 - 10), (w, ew_y2 + 10), (125, 128, 126), -1)
        cv2.rectangle(canvas, (ns_x1 - 10, 0), (ns_x2 + 10, h), (125, 128, 126), -1)
        cv2.rectangle(canvas, (0, ew_y1), (w, ew_y2), (62, 64, 66), -1)
        cv2.rectangle(canvas, (ns_x1, 0), (ns_x2, h), (62, 64, 66), -1)

        # Center median lines & lane dividers
        mid_y = (ew_y1 + ew_y2) // 2
        mid_x = (ns_x1 + ns_x2) // 2
        cv2.line(canvas, (0, mid_y), (ns_x1 - 18, mid_y), (70, 195, 235), 2)
        cv2.line(canvas, (ns_x2 + 18, mid_y), (w, mid_y), (70, 195, 235), 2)
        cv2.line(canvas, (mid_x, 0), (mid_x, ew_y1 - 18), (70, 195, 235), 2)
        cv2.line(canvas, (mid_x, ew_y2 + 18), (mid_x, h), (70, 195, 235), 2)

        # Stop bars
        cv2.line(canvas, (ns_x1 - 14, mid_y + 4), (ns_x1 - 14, ew_y2 - 6), (225, 225, 225), 4)
        cv2.line(canvas, (ns_x2 + 14, ew_y1 + 6), (ns_x2 + 14, mid_y - 4), (225, 225, 225), 4)
        cv2.line(canvas, (ns_x1 + 6, ew_y1 - 14), (mid_x - 4, ew_y1 - 14), (225, 225, 225), 4)
        cv2.line(canvas, (mid_x + 4, ew_y2 + 14), (ns_x2 - 6, ew_y2 + 14), (225, 225, 225), 4)

        return canvas

    @staticmethod
    def _try_load_ultralytics_bus_crop() -> Optional[np.ndarray]:
        """Extract real photographic bus crop from bundled Ultralytics asset if present."""
        try:
            import ultralytics

            asset = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
            if asset.exists():
                img = cv2.imread(str(asset))
                if img is not None:
                    # Crop central transit bus region from bus.jpg
                    h, w = img.shape[:2]
                    crop = img[int(0.21 * h) : int(0.76 * h), int(0.03 * w) : int(0.97 * w)]
                    return cv2.resize(crop, (150, 96), interpolation=cv2.INTER_AREA)
        except Exception:
            pass
        return None

    def _create_agents(self) -> List[_SimVehicleAgent]:
        w, h = float(self.width), float(self.height)
        return [
            # Eastbound straight car (crosses West_Approach -> Intersection -> East_Approach)
            _SimVehicleAgent(
                kind="car",
                waypoints=[(0.04 * w, 0.58 * h), (0.96 * w, 0.58 * h)],
                speed_px_s=210.0,
                phase_offset_s=0.0,
                body_bgr=(45, 75, 215),
            ),
            # Westbound bus (crosses East_Approach -> Intersection -> West_Approach)
            _SimVehicleAgent(
                kind="bus",
                waypoints=[(0.96 * w, 0.42 * h), (0.04 * w, 0.42 * h)],
                speed_px_s=165.0,
                phase_offset_s=0.6,
                body_bgr=(215, 155, 45),
            ),
            # Southbound -> Eastbound left-turning car
            _SimVehicleAgent(
                kind="car",
                waypoints=[
                    (0.43 * w, 0.05 * h),
                    (0.43 * w, 0.54 * h),
                    (0.50 * w, 0.60 * h),
                    (0.95 * w, 0.60 * h),
                ],
                speed_px_s=185.0,
                phase_offset_s=1.2,
                body_bgr=(220, 225, 230),
                pause_window=(0.24, 0.32),  # Brief queue pause before intersection stop bar
            ),
            # Northbound straight truck
            _SimVehicleAgent(
                kind="truck",
                waypoints=[(0.57 * w, 0.95 * h), (0.57 * w, 0.05 * h)],
                speed_px_s=175.0,
                phase_offset_s=0.3,
                body_bgr=(65, 175, 230),
            ),
            # Eastbound -> Southbound right-turning car
            _SimVehicleAgent(
                kind="car",
                waypoints=[
                    (0.05 * w, 0.63 * h),
                    (0.41 * w, 0.63 * h),
                    (0.44 * w, 0.68 * h),
                    (0.44 * w, 0.95 * h),
                ],
                speed_px_s=170.0,
                phase_offset_s=2.1,
                body_bgr=(65, 185, 85),
            ),
        ]

    def read(self) -> Tuple[bool, np.ndarray]:
        t = self.frame_idx / self.fps
        self.frame_idx += 1
        frame = self._bg.copy()

        for ag in self._agents:
            pos, heading_rad = self._sample_agent_pose(ag, t)
            self._draw_vehicle(frame, ag, pos, heading_rad)

        return True, frame

    @staticmethod
    def _sample_agent_pose(ag: _SimVehicleAgent, t: float) -> Tuple[Tuple[float, float], float]:
        pts = ag.waypoints
        seg_lens = [
            math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            for i in range(len(pts) - 1)
        ]
        total_len = max(1.0, sum(seg_lens))
        travel_dur = total_len / max(10.0, ag.speed_px_s)
        pause_dur = 1.2 if ag.pause_window is not None else 0.0
        cycle = travel_dur + pause_dur

        local_t = (t + ag.phase_offset_s) % cycle
        raw_prog = local_t / cycle

        if ag.pause_window is not None:
            p1, p2 = ag.pause_window
            if raw_prog < p1:
                dist_frac = raw_prog / (1.0 - (p2 - p1))
            elif raw_prog <= p2:
                dist_frac = p1 / (1.0 - (p2 - p1))
            else:
                dist_frac = (raw_prog - (p2 - p1)) / (1.0 - (p2 - p1))
            dist_frac = max(0.0, min(0.999, dist_frac))
        else:
            dist_frac = min(0.999, local_t / travel_dur)

        target_d = dist_frac * total_len
        acc = 0.0
        for i, sl in enumerate(seg_lens):
            if acc + sl >= target_d or i == len(seg_lens) - 1:
                u = (target_d - acc) / max(1e-6, sl)
                x = pts[i][0] + u * (pts[i + 1][0] - pts[i][0])
                y = pts[i][1] + u * (pts[i + 1][1] - pts[i][1])
                hdg = math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
                return (x, y), hdg
            acc += sl
        return pts[-1], 0.0

    def _draw_vehicle(
        self,
        frame: np.ndarray,
        ag: _SimVehicleAgent,
        pos: Tuple[float, float],
        heading_rad: float,
    ) -> None:
        cx, cy = int(round(pos[0])), int(round(pos[1]))

        # Use real Ultralytics bus sprite for bus agent when available for high-realism YOLO firing
        if ag.kind == "bus" and self._bus_sprite is not None:
            sh, sw = self._bus_sprite.shape[:2]
            x1, y1 = cx - sw // 2, cy - sh // 2
            x2, y2 = x1 + sw, y1 + sh
            if 0 <= x1 and 0 <= y1 and x2 <= self.width and y2 <= self.height:
                frame[y1:y2, x1:x2] = self._bus_sprite
                return

        # Render detailed oblique-styled vehicle (wheels, shadow, body, cabin glass, lights) so YOLO recognizes car/truck
        if ag.kind == "truck":
            vw, vh = 104, 58
        elif ag.kind == "bus":
            vw, vh = 128, 62
        else:
            vw, vh = 86, 48

        sprite = np.full((vh + 24, vw + 24, 3), 0, dtype=np.uint8)
        mask = np.zeros((vh + 24, vw + 24), dtype=np.uint8)
        ox, oy = 12, 12

        # Ground shadow
        cv2.ellipse(sprite, (ox + vw // 2, oy + vh - 3), (vw // 2 + 2, 10), 0, 0, 360, (28, 30, 32), -1, cv2.LINE_AA)
        cv2.ellipse(mask, (ox + vw // 2, oy + vh - 3), (vw // 2 + 2, 10), 0, 0, 360, 255, -1)

        # Lower chassis & upper cabin profile (3/4 oblique vehicle silhouette recognized reliably by COCO YOLO)
        body_pts = np.array(
            [
                [ox + 4, oy + vh - 10],
                [ox + 6, oy + vh // 2],
                [ox + int(0.24 * vw), oy + 6],
                [ox + int(0.74 * vw), oy + 6],
                [ox + vw - 6, oy + vh // 2 - 2],
                [ox + vw - 3, oy + vh - 10],
            ],
            dtype=np.int32,
        )
        if ag.kind == "truck":
            # Box cargo trailer + front cab
            cv2.rectangle(sprite, (ox + 4, oy + 6), (ox + int(0.68 * vw), oy + vh - 10), (225, 228, 232), -1)
            cv2.rectangle(mask, (ox + 4, oy + 6), (ox + int(0.68 * vw), oy + vh - 10), 255, -1)
            cab_pts = np.array(
                [
                    [ox + int(0.68 * vw), oy + 14],
                    [ox + int(0.86 * vw), oy + 14],
                    [ox + vw - 4, oy + vh // 2],
                    [ox + vw - 4, oy + vh - 10],
                    [ox + int(0.68 * vw), oy + vh - 10],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(sprite, [cab_pts], ag.body_bgr, cv2.LINE_AA)
            cv2.fillPoly(mask, [cab_pts], 255)
            # Cab window
            win_pts = np.array(
                [
                    [ox + int(0.72 * vw), oy + 18],
                    [ox + int(0.84 * vw), oy + 18],
                    [ox + vw - 9, oy + vh // 2 - 1],
                    [ox + int(0.72 * vw), oy + vh // 2 - 1],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(sprite, [win_pts], (45, 55, 65), cv2.LINE_AA)
        else:
            cv2.fillPoly(sprite, [body_pts], ag.body_bgr, cv2.LINE_AA)
            cv2.fillPoly(mask, [body_pts], 255)
            # Side windows / windshield
            win_pts = np.array(
                [
                    [ox + int(0.27 * vw), oy + 11],
                    [ox + int(0.71 * vw), oy + 11],
                    [ox + int(0.82 * vw), oy + vh // 2 - 1],
                    [ox + int(0.18 * vw), oy + vh // 2 - 1],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(sprite, [win_pts], (42, 52, 62), cv2.LINE_AA)
            cv2.line(sprite, (ox + int(0.50 * vw), oy + 11), (ox + int(0.50 * vw), oy + vh - 12), (30, 35, 40), 2)

        # Headlights & taillights
        cv2.circle(sprite, (ox + vw - 5, oy + vh // 2 + 5), 3, (210, 245, 255), -1)
        cv2.circle(sprite, (ox + 6, oy + vh // 2 + 4), 3, (30, 35, 230), -1)

        # Wheels + rims
        wheel_r = 10 if ag.kind != "car" else 9
        for wx in (ox + int(0.24 * vw), ox + int(0.77 * vw)):
            wy = oy + vh - 8
            cv2.circle(sprite, (wx, wy), wheel_r, (20, 22, 24), -1, cv2.LINE_AA)
            cv2.circle(mask, (wx, wy), wheel_r, 255, -1)
            cv2.circle(sprite, (wx, wy), wheel_r - 4, (165, 170, 175), -1, cv2.LINE_AA)

        # Flip horizontally when traveling Westbound so vehicle faces direction of travel
        if math.cos(heading_rad) < -0.2:
            sprite = cv2.flip(sprite, 1)
            mask = cv2.flip(mask, 1)

        sh, sw = sprite.shape[:2]
        x1, y1 = cx - sw // 2, cy - sh // 2
        x2, y2 = x1 + sw, y1 + sh

        # Clip cleanly to canvas boundaries
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(self.width, x2), min(self.height, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            return
        sx1, sy1 = cx1 - x1, cy1 - y1
        sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)

        roi = frame[cy1:cy2, cx1:cx2]
        m_sub = mask[sy1:sy2, sx1:sx2] > 0
        roi[m_sub] = sprite[sy1:sy2, sx1:sx2][m_sub]


class VideoStream:
    """Unified low-latency camera/RTSP reader and sequential file/synthetic playback stream."""

    def __init__(self, config: VideoConfig) -> None:
        self.cfg = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._synthetic: Optional[SyntheticIntersectionStream] = None
        self._is_live_stream = False
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0
        self._read_seq: int = 0
        self.width: int = config.width
        self.height: int = config.height
        self.fps: float = config.fps

    def start(self) -> bool:
        src = str(self.cfg.source).strip()
        if src.lower() == "synthetic":
            self._synthetic = SyntheticIntersectionStream(self.cfg.width, self.cfg.height, self.cfg.fps)
            self._running = True
            logger.info("Opened synthetic 4-way intersection stream (%dx%d @ %.1f FPS).", self.width, self.height, self.fps)
            return True

        if src.isdigit():
            open_target: int | str = int(src)
            self._is_live_stream = True
        else:
            open_target = src
            lower = src.lower()
            self._is_live_stream = lower.startswith(("rtsp://", "rtsps://", "udp://", "http://", "https://"))
            if not self._is_live_stream and not Path(src).exists():
                logger.error("Video file does not exist: %s", src)
                return False

        self._cap = cv2.VideoCapture(open_target)
        if not self._cap.isOpened():
            logger.error("Failed to open video source: %s", src)
            return False

        if isinstance(open_target, int):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        if self._is_live_stream:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, first = self._cap.read()
        if not ok or first is None:
            logger.error("Failed to read initial frame from '%s'.", src)
            self._cap.release()
            return False

        self.height, self.width = first.shape[:2]
        reported_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= reported_fps <= 240.0:
            self.fps = reported_fps

        self._latest_frame = first
        self._latest_ts = time.time()
        self._latest_seq = 1
        self._running = True

        if self.cfg.threaded and self._is_live_stream:
            self._thread = threading.Thread(target=self._grab_loop, name="video-grab", daemon=True)
            self._thread.start()

        return True

    def _grab_loop(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = time.time()
                self._latest_seq += 1

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        if not self._running:
            return False, None, 0.0

        if self._synthetic is not None:
            # Advance synthetic sim clock deterministically at 1/fps seconds per frame!
            sim_ts = 1_700_000_000.0 + (self._synthetic.frame_idx / self.fps)
            ok, frame = self._synthetic.read()
            return ok, frame, sim_ts

        if self._thread is not None:
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and self._running:
                with self._lock:
                    if self._latest_seq > self._read_seq and self._latest_frame is not None:
                        self._read_seq = self._latest_seq
                        return True, self._latest_frame.copy(), self._latest_ts
                time.sleep(0.004)
            return False, None, 0.0

        if self._read_seq == 0 and self._latest_frame is not None:
            self._read_seq = 1
            return True, self._latest_frame, self._latest_ts

        if self._cap is None:
            return False, None, 0.0
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, 0.0
        self._read_seq += 1
        # Use video-FPS progression for deterministic speed/flow metrics on recorded video files
        file_ts = self._latest_ts + (self._read_seq / max(1.0, self.fps))
        return True, frame, file_ts

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
