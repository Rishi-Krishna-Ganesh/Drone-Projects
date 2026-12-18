"""Command-line interface for UAV Human Detection, Tracking, and ArduPilot Telemetry Control."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional, Sequence

from .config import load_config
from .pipeline import UAVTrackingPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uav-tracker",
        description="AI-Based UAV Human Detection, Tracking, Geo-Logging & Bounded ArduPilot Telemetry Control",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Video source: camera index ('0'), RTSP/UDP URL, video file path, or 'synthetic'",
    )
    parser.add_argument(
        "--mavlink",
        type=str,
        default=None,
        help="ArduPilot telemetry endpoint (e.g. 'COM5', '/dev/ttyUSB0', 'udp:127.0.0.1:14550')",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=None,
        help="Telemetry serial baud rate (default: 57600 for SiK radios; use 115200/921600 for USB/UART)",
    )
    parser.add_argument(
        "--mock-telemetry",
        action="store_true",
        help="Run built-in kinematic ArduPilot MAVLink simulator for bench testing without drone radio",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ultralytics YOLO weights path (e.g. 'yolo11n.pt', 'yolo11s.pt', or VisDrone 'best.pt')",
    )
    parser.add_argument(
        "--tracker",
        choices=["botsort", "bytetrack", "deepsort_kalman", "detect_only"],
        default=None,
        help="Multi-object tracking algorithm ('botsort', 'bytetrack', 'deepsort_kalman', or 'detect_only')",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Run pure YOLO person detection without tracking",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="YOLO detection confidence threshold (default: 0.30)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="YOLO inference image resolution (default: 640; use 960/1280 for high-altitude small targets)",
    )
    parser.add_argument(
        "--control-mode",
        choices=["yaw_only", "yaw_and_position"],
        default=None,
        help="Bounded autopilot control mode ('yaw_only' or 'yaw_and_position')",
    )
    parser.add_argument(
        "--engage-follow",
        action="store_true",
        help="Start with FOLLOW mode armed (still requires ArduPilot GUIDED + ARMED interlocks)",
    )
    parser.add_argument(
        "--auto-lock-first",
        action="store_true",
        help="Automatically lock onto the first detected person if no target is currently selected",
    )
    parser.add_argument(
        "--gimbal-pitch",
        type=float,
        default=None,
        help="Camera pitch angle in degrees below horizon (negative = downward, e.g. -35.0)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable interactive OpenCV GUI window (useful on headless companion computers or CI)",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Disable saving annotated MP4 video recording",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Root directory for mission recordings and GPS observation logs (default: outputs)",
    )
    parser.add_argument(
        "--session-name",
        type=str,
        default=None,
        help="Optional custom subfolder name for this mission run",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame count limit before automatic clean exit",
    )
    parser.add_argument("--web-gcs", action="store_true", help="Start live Web GCS dashboard (MJPEG video + telemetry + controls)")
    parser.add_argument("--web-port", type=int, default=8081, help="Port for Web GCS dashboard (default: 8081)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = build_parser()
    args = parser.parse_args(argv)

    from pathlib import Path

    cfg_path = Path(args.config) if args.config and Path(args.config).exists() else None
    cfg = load_config(cfg_path)

    if args.source is not None:
        cfg.video.source = args.source
    if args.mavlink is not None:
        cfg.mavlink.connection_string = args.mavlink
    if args.baud is not None:
        cfg.mavlink.baud = args.baud
    if args.mock_telemetry:
        cfg.mavlink.mock = True
    if args.model is not None:
        cfg.detector.model_path = args.model
    if args.tracker is not None:
        cfg.tracker.backend = args.tracker
    if args.detect_only:
        cfg.tracker.backend = "detect_only"
    if args.conf is not None:
        cfg.detector.conf_thres = args.conf
    if args.imgsz is not None:
        cfg.detector.imgsz = args.imgsz
    if args.control_mode is not None:
        cfg.control.mode = args.control_mode
    if args.engage_follow:
        cfg.control.engage_on_start = True
    if args.gimbal_pitch is not None:
        cfg.camera_geometry.gimbal_pitch_deg = args.gimbal_pitch
    if args.headless:
        cfg.output.display_hud = False
    if args.no_record:
        cfg.output.record_video = False
    if args.output_dir is not None:
        cfg.output.output_dir = args.output_dir
    if args.session_name is not None:
        cfg.output.session_name = args.session_name

    cfg.validate()

    pipeline = UAVTrackingPipeline(
        config=cfg,
        auto_lock_first=args.auto_lock_first,
        max_frames=args.max_frames,
        web_gcs=args.web_gcs,
        web_port=args.web_port,
    )
    pipeline.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
