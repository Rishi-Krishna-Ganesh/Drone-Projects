"""Video ingestion for USB/CSI cameras, RTSP/UDP gimbal streams, video files, and synthetic sim."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import VideoConfig

logger = logging.getLogger(__name__)


class SyntheticAerialStream:
    """Generates a deterministic aerial ground scene with moving human targets for bench testing."""

    def __init__(self, width: int = 1280, height: int = 720, fps: float = 30.0) -> None:
        self.width = width
        self.height = height
        self.fps = max(1.0, fps)
        self.frame_idx = 0
        self._start_t = time.monotonic()

    def read(self) -> Tuple[bool, np.ndarray]:
        t = self.frame_idx / self.fps
        self.frame_idx += 1

        # Ground terrain canvas (muted grass/asphalt aerial aesthetic)
        frame = np.full((self.height, self.width, 3), (58, 76, 62), dtype=np.uint8)

        # Subtle ground grid & road to visualize motion
        step = 120
        for x in range(0, self.width, step):
            cv2.line(frame, (x, 0), (x, self.height), (66, 86, 70), 1)
        for y in range(0, self.height, step):
            cv2.line(frame, (0, y), (self.width, y), (66, 86, 70), 1)

        road_y1, road_y2 = int(self.height * 0.36), int(self.height * 0.64)
        cv2.rectangle(frame, (0, road_y1), (self.width, road_y2), (72, 74, 76), -1)
        for x in range(20, self.width, 90):
            cv2.rectangle(
                frame,
                (x, (road_y1 + road_y2) // 2 - 3),
                (x + 45, (road_y1 + road_y2) // 2 + 3),
                (170, 175, 175),
                -1,
            )

        # Draw 3 articulated human figures walking along smooth trajectories
        actors = [
            # (cx_fn, cy_fn, shirt_bgr, pants_bgr, scale)
            (
                int(self.width * (0.50 + 0.24 * math.sin(0.45 * t))),
                int(self.height * (0.50 + 0.12 * math.cos(0.35 * t))),
                (45, 95, 210),
                (45, 50, 65),
                1.05,
            ),
            (
                int(self.width * (0.28 + 0.16 * math.cos(0.30 * t))),
                int(self.height * (0.30 + 0.10 * math.sin(0.40 * t))),
                (200, 150, 50),
                (40, 45, 50),
                0.95,
            ),
            (
                int(self.width * (0.72 - 0.18 * math.sin(0.28 * t))),
                int(self.height * (0.72 - 0.10 * math.cos(0.32 * t))),
                (70, 180, 90),
                (50, 50, 55),
                1.0,
            ),
        ]

        for cx, cy, shirt, pants, scale in actors:
            self._draw_person(frame, cx, cy, shirt, pants, scale, phase=t * 4.5)

        return True, frame

    @staticmethod
    def _draw_person(
        img: np.ndarray,
        cx: int,
        cy: int,
        shirt_bgr: Tuple[int, int, int],
        pants_bgr: Tuple[int, int, int],
        scale: float,
        phase: float,
    ) -> None:
        h_total = int(108 * scale)
        top_y = cy - h_total // 2
        head_r = max(6, int(10 * scale))
        head_cy = top_y + head_r + 2

        # Ground shadow
        cv2.ellipse(
            img,
            (cx + int(6 * scale), cy + h_total // 2),
            (int(18 * scale), int(7 * scale)),
            0,
            0,
            360,
            (38, 44, 40),
            -1,
            cv2.LINE_AA,
        )

        # Legs (animated stride)
        hip_y = top_y + int(56 * scale)
        foot_y = top_y + h_total
        stride = int(8 * scale * math.sin(phase))
        leg_thick = max(4, int(7 * scale))
        cv2.line(img, (cx - int(6 * scale), hip_y), (cx - int(7 * scale) + stride, foot_y), pants_bgr, leg_thick, cv2.LINE_AA)
        cv2.line(img, (cx + int(6 * scale), hip_y), (cx + int(7 * scale) - stride, foot_y), pants_bgr, leg_thick, cv2.LINE_AA)

        # Torso
        torso_top = head_cy + head_r + 2
        cv2.rectangle(
            img,
            (cx - int(13 * scale), torso_top),
            (cx + int(13 * scale), hip_y + 2),
            shirt_bgr,
            -1,
        )

        # Arms
        arm_thick = max(3, int(5 * scale))
        shoulder_y = torso_top + int(5 * scale)
        hand_y = hip_y + int(4 * scale)
        cv2.line(
            img,
            (cx - int(14 * scale), shoulder_y),
            (cx - int(19 * scale) - stride // 2, hand_y),
            shirt_bgr,
            arm_thick,
            cv2.LINE_AA,
        )
        cv2.line(
            img,
            (cx + int(14 * scale), shoulder_y),
            (cx + int(19 * scale) + stride // 2, hand_y),
            shirt_bgr,
            arm_thick,
            cv2.LINE_AA,
        )

        # Head & hair
        cv2.circle(img, (cx, head_cy), head_r, (165, 190, 220), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, head_cy - 2), (head_r, head_r // 2 + 2), 0, 180, 360, (40, 35, 30), -1, cv2.LINE_AA)

    def get_synthetic_boxes(self, t_frame: Optional[int] = None) -> list[tuple[float, float, float, float]]:
        """Optional helper returning ground-truth boxes for unit tests."""
        idx = max(0, (self.frame_idx - 1) if t_frame is None else t_frame)
        t = idx / self.fps
        centers = [
            (
                int(self.width * (0.50 + 0.24 * math.sin(0.45 * t))),
                int(self.height * (0.50 + 0.12 * math.cos(0.35 * t))),
                1.05,
            ),
            (
                int(self.width * (0.28 + 0.16 * math.cos(0.30 * t))),
                int(self.height * (0.30 + 0.10 * math.sin(0.40 * t))),
                0.95,
            ),
            (
                int(self.width * (0.72 - 0.18 * math.sin(0.28 * t))),
                int(self.height * (0.72 - 0.10 * math.cos(0.32 * t))),
                1.0,
            ),
        ]
        boxes = []
        for cx, cy, scale in centers:
            w = 46.0 * scale
            h = 112.0 * scale
            boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        return boxes


class VideoStream:
    """Unified low-latency video reader for live cameras/RTSP and deterministic file playback."""

    def __init__(self, config: VideoConfig) -> None:
        self.cfg = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._synthetic: Optional[SyntheticAerialStream] = None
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

    @property
    def is_synthetic(self) -> bool:
        return self._synthetic is not None

    def start(self) -> bool:
        src = str(self.cfg.source).strip()
        if src.lower() == "synthetic":
            self._synthetic = SyntheticAerialStream(self.cfg.width, self.cfg.height, self.cfg.fps)
            self._running = True
            logger.info("Opened synthetic aerial video stream (%dx%d @ %.1f FPS).", self.width, self.height, self.fps)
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
            logger.error("Opened video source '%s', but failed to read initial frame.", src)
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

        # Only spawn background frame-dropper thread for live cameras/RTSP; keep files sequential
        if self.cfg.threaded and self._is_live_stream:
            self._thread = threading.Thread(target=self._grab_loop, name="video-grab", daemon=True)
            self._thread.start()

        logger.info(
            "Video source '%s' active (%dx%d @ %.1f FPS, live=%s, threaded=%s)",
            src,
            self.width,
            self.height,
            self.fps,
            self._is_live_stream,
            self._thread is not None,
        )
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
        """Read next video frame and capture timestamp."""
        if not self._running:
            return False, None, 0.0

        if self._synthetic is not None:
            ok, frame = self._synthetic.read()
            return ok, frame, time.time()

        if self._thread is not None:
            # Wait briefly for a fresh frame from live camera thread
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and self._running:
                with self._lock:
                    if self._latest_seq > self._read_seq and self._latest_frame is not None:
                        self._read_seq = self._latest_seq
                        return True, self._latest_frame.copy(), self._latest_ts
                time.sleep(0.004)
            return False, None, 0.0

        # Sequential file read (return cached initial frame on very first read)
        if self._read_seq == 0 and self._latest_frame is not None:
            self._read_seq = 1
            return True, self._latest_frame, self._latest_ts

        if self._cap is None:
            return False, None, 0.0
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, 0.0
        self._read_seq += 1
        return True, frame, time.time()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
