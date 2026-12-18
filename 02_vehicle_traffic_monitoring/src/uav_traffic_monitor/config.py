"""Typed configuration for aerial vehicle detection, traffic analytics, and ArduPilot station control."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, List, Optional
import yaml


@dataclass
class VideoConfig:
    source: str = "0"  # Camera index ("0"), RTSP/UDP URL, video file path, or "synthetic"
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    threaded: bool = True


@dataclass
class DetectorConfig:
    model_path: str = "yolo11n.pt"
    conf_thres: float = 0.28
    iou_thres: float = 0.45
    imgsz: int = 640
    device: str = "auto"
    vehicle_classes: Optional[List[int]] = None  # Auto-detects COCO or VisDrone vehicle classes if None


@dataclass
class TrackerConfig:
    backend: str = "bytetrack"  # "bytetrack" or "botsort"
    tracker_yaml: str = "configs/botsort_nadir.yaml"
    trail_length: int = 90
    min_track_age_for_count: int = 2
    velocity_ema_alpha: float = 0.30
    stale_track_timeout_s: float = 2.0


@dataclass
class CameraGeometryConfig:
    hfov_deg: float = 78.0
    vfov_deg: float = 47.0
    gimbal_pitch_deg: float = -88.0  # Near-nadir (-90 = straight down)
    gimbal_yaw_offset_deg: float = 0.0
    stabilized_gimbal: bool = True


@dataclass
class CountingLineSpec:
    name: str
    p1_norm: List[float]  # [x, y] in normalized [0..1] frame coordinates
    p2_norm: List[float]  # [x, y] in normalized [0..1] frame coordinates


@dataclass
class RoadPolygonSpec:
    name: str
    points_norm: List[List[float]]  # [[x1, y1], [x2, y2], ...] in normalized [0..1]


def _default_counting_lines() -> List[CountingLineSpec]:
    return [
        CountingLineSpec("North_Approach", [0.36, 0.24], [0.64, 0.24]),
        CountingLineSpec("South_Approach", [0.36, 0.76], [0.64, 0.76]),
        CountingLineSpec("West_Approach", [0.24, 0.34], [0.24, 0.66]),
        CountingLineSpec("East_Approach", [0.76, 0.34], [0.76, 0.66]),
    ]


def _default_road_polygons() -> List[RoadPolygonSpec]:
    return [
        RoadPolygonSpec(
            "Intersection_Box",
            [[0.34, 0.30], [0.66, 0.30], [0.66, 0.70], [0.34, 0.70]],
        ),
        RoadPolygonSpec(
            "East_West_Arterial",
            [[0.08, 0.33], [0.92, 0.33], [0.92, 0.67], [0.08, 0.67]],
        ),
        RoadPolygonSpec(
            "North_South_Arterial",
            [[0.35, 0.08], [0.65, 0.08], [0.65, 0.92], [0.35, 0.92]],
        ),
    ]


@dataclass
class AnalyticsConfig:
    counting_lines: List[CountingLineSpec] = field(default_factory=_default_counting_lines)
    road_polygons: List[RoadPolygonSpec] = field(default_factory=_default_road_polygons)
    queue_speed_thres_kmh: float = 5.5
    min_turn_angle_deg: float = 32.0
    uturn_angle_deg: float = 135.0
    timeseries_sample_period_s: float = 1.0
    rolling_flow_window_s: float = 30.0
    congestion_moderate_occ_pct: float = 10.0
    congestion_heavy_occ_pct: float = 22.0
    congestion_gridlock_occ_pct: float = 35.0
    max_trajectory_clusters: int = 4


@dataclass
class MavlinkConfig:
    connection_string: str = "udp:127.0.0.1:14550"
    baud: int = 57600
    source_system: int = 246
    source_component: int = 191
    telemetry_rate_hz: int = 8
    heartbeat_timeout_s: float = 2.5
    connect_timeout_s: float = 8.0
    mock: bool = False
    mock_initial_lat: float = 28.613900
    mock_initial_lon: float = 77.209000
    mock_initial_alt_m: float = 42.0
    mock_initial_yaw_deg: float = 0.0


@dataclass
class StationControlConfig:
    """Safety-bounded ArduPilot station-keeping & framing control for nadir traffic monitoring."""

    engage_on_start: bool = False
    require_guided_mode: bool = True
    command_rate_hz: float = 10.0

    # Station-keep & heading lock gains (aligns UAV over road anchor & prevents yaw drift)
    kp_position_hold: float = 0.35  # m/s per meter drift from anchor GPS
    kp_heading_hold: float = 1.2    # deg/s per degree heading drift from locked road azimuth
    heading_deadband_deg: float = 1.5
    position_deadband_m: float = 0.6

    # Manual operator framing nudge step (W/A/S/D shifts anchor or nudges velocity)
    nudge_step_m: float = 1.5
    yaw_step_deg: float = 5.0

    # Strict Safety Bounds
    max_horizontal_speed_m_s: float = 1.2
    max_yaw_rate_deg_s: float = 15.0
    min_altitude_m: float = 8.0
    max_altitude_m: float = 120.0
    max_excursion_m: float = 35.0
    min_gps_fix_type: int = 3


@dataclass
class OutputConfig:
    output_dir: str = "outputs"
    session_name: Optional[str] = None
    record_video: bool = True
    generate_charts: bool = True
    generate_html_dashboard: bool = True
    export_qgis_geojson: bool = True
    display_hud: bool = True


@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    camera_geometry: CameraGeometryConfig = field(default_factory=CameraGeometryConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    mavlink: MavlinkConfig = field(default_factory=MavlinkConfig)
    station_control: StationControlConfig = field(default_factory=StationControlConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        if self.tracker.backend not in ("bytetrack", "botsort"):
            raise ValueError(f"Unsupported tracker.backend: {self.tracker.backend}")
        if not (0.0 < self.station_control.max_horizontal_speed_m_s <= 4.0):
            raise ValueError("max_horizontal_speed_m_s must be in (0, 4.0] m/s.")
        if not (0.0 < self.station_control.max_yaw_rate_deg_s <= 45.0):
            raise ValueError("max_yaw_rate_deg_s must be in (0, 45.0] deg/s.")
        if self.station_control.min_altitude_m >= self.station_control.max_altitude_m:
            raise ValueError("min_altitude_m must be strictly less than max_altitude_m.")
        if self.station_control.max_excursion_m <= 0.0:
            raise ValueError("max_excursion_m must be positive.")
        for line in self.analytics.counting_lines:
            if len(line.p1_norm) != 2 or len(line.p2_norm) != 2:
                raise ValueError(f"Counting line '{line.name}' requires 2D endpoints [x, y].")
        for poly in self.analytics.road_polygons:
            if len(poly.points_norm) < 3:
                raise ValueError(f"Road polygon '{poly.name}' requires at least 3 vertices.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_simple(instance: Any, updates: dict[str, Any], skip_keys: set[str] | None = None) -> None:
    skip = skip_keys or set()
    for k, v in updates.items():
        if k not in skip and hasattr(instance, k) and v is not None:
            setattr(instance, k, v)


def load_config(path: Optional[str | Path] = None) -> AppConfig:
    cfg = AppConfig()
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        for section_name in ("video", "detector", "tracker", "camera_geometry", "mavlink", "station_control", "output"):
            if isinstance(raw.get(section_name), dict):
                _merge_simple(getattr(cfg, section_name), raw[section_name])

        if isinstance(raw.get("analytics"), dict):
            araw = raw["analytics"]
            _merge_simple(cfg.analytics, araw, skip_keys={"counting_lines", "road_polygons"})
            if isinstance(araw.get("counting_lines"), list):
                cfg.analytics.counting_lines = [
                    CountingLineSpec(
                        name=str(item["name"]),
                        p1_norm=[float(item["p1_norm"][0]), float(item["p1_norm"][1])],
                        p2_norm=[float(item["p2_norm"][0]), float(item["p2_norm"][1])],
                    )
                    for item in araw["counting_lines"]
                ]
            if isinstance(araw.get("road_polygons"), list):
                cfg.analytics.road_polygons = [
                    RoadPolygonSpec(
                        name=str(item["name"]),
                        points_norm=[[float(pt[0]), float(pt[1])] for pt in item["points_norm"]],
                    )
                    for item in araw["road_polygons"]
                ]

    cfg.validate()
    return cfg
