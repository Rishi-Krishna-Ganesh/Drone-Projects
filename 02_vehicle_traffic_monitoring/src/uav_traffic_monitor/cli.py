"""CLI parser and entrypoint for UAV Vehicle Detection, Traffic Analytics & ArduPilot Control."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import Optional, Sequence

from .config import load_config
from .pipeline import UAVTrafficPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uav-traffic",
        description="Aerial Vehicle Detection, Traffic Flow & Congestion Analytics, QGIS GeoJSON & ArduPilot Station Control",
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file")
    parser.add_argument("--source", type=str, default=None, help="Video source: '0', RTSP/UDP URL, file path, or 'synthetic'")
    parser.add_argument("--mavlink", type=str, default=None, help="ArduPilot telemetry endpoint ('COM5', '/dev/ttyUSB0', 'udp:127.0.0.1:14550')")
    parser.add_argument("--baud", type=int, default=None, help="Serial telemetry baud rate (default: 57600)")
    parser.add_argument("--mock-telemetry", action="store_true", help="Run built-in kinematic ArduPilot simulator for bench testing")
    parser.add_argument("--altitude", type=float, default=None, help="Initial simulated AGL altitude in meters when using --mock-telemetry")
    parser.add_argument("--model", type=str, default=None, help="YOLO checkpoint ('yolo11n.pt', 'yolo11s.pt', or VisDrone 'best.pt')")
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default=None, help="Tracking algorithm ('bytetrack' or 'botsort')")
    parser.add_argument("--conf", type=float, default=None, help="Detection confidence threshold (default: 0.28)")
    parser.add_argument("--imgsz", type=int, default=None, help="YOLO inference size (use 960 or 1280 for high-altitude nadir footage)")
    parser.add_argument("--gimbal-pitch", type=float, default=None, help="Camera gimbal pitch in degrees (default: -88.0 near-nadir)")
    parser.add_argument("--engage-station-hold", action="store_true", help="Arm ArduPilot GUIDED station-keeping on startup")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV display window")
    parser.add_argument("--no-record", action="store_true", help="Skip saving annotated MP4 footage")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for videos, charts, dashboard & GeoJSON")
    parser.add_argument("--session-name", type=str, default=None, help="Custom output session folder name")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop automatically after processing N frames")
    parser.add_argument("--web-gcs", action="store_true", help="Start live Web GCS dashboard (MJPEG video + telemetry + controls)")
    parser.add_argument("--web-port", type=int, default=8080, help="Port for Web GCS dashboard (default: 8080)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)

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
    if args.altitude is not None:
        cfg.mavlink.mock_initial_alt_m = args.altitude
    if args.model is not None:
        cfg.detector.model_path = args.model
    if args.tracker is not None:
        cfg.tracker.backend = args.tracker
    if args.conf is not None:
        cfg.detector.conf_thres = args.conf
    if args.imgsz is not None:
        cfg.detector.imgsz = args.imgsz
    if args.gimbal_pitch is not None:
        cfg.camera_geometry.gimbal_pitch_deg = args.gimbal_pitch
    if args.engage_station_hold:
        cfg.station_control.engage_on_start = True
    if args.headless:
        cfg.output.display_hud = False
    if args.no_record:
        cfg.output.record_video = False
    if args.output_dir is not None:
        cfg.output.output_dir = args.output_dir
    if args.session_name is not None:
        cfg.output.session_name = args.session_name

    cfg.validate()

    pipeline = UAVTrafficPipeline(
        config=cfg,
        max_frames=args.max_frames,
        web_gcs=args.web_gcs,
        web_port=args.web_port,
    )
    pipeline.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
