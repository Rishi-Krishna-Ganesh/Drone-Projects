"""Typed configuration management with safety bounds validation."""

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
    conf_thres: float = 0.30
    iou_thres: float = 0.45
    imgsz: int = 640
    device: str = "auto"  # "auto", "cuda:0", "cpu"
    person_classes: Optional[List[int]] = None  # Auto-resolved from model names if None


@dataclass
class TrackerConfig:
    backend: str = "botsort"  # "botsort", "bytetrack", or "deepsort_kalman"
    tracker_yaml: str = "configs/botsort_aerial.yaml"
    enable_reid_recovery: bool = True
    reid_similarity_thres: float = 0.74
    max_reid_age_s: float = 5.0
    max_age_frames: int = 45
    min_hits: int = 2
    iou_threshold: float = 0.25
    trail_length: int = 60
    kalman_process_noise: float = 0.03
    kalman_measurement_noise: float = 0.15


@dataclass
class CameraGeometryConfig:
    hfov_deg: float = 78.0
    vfov_deg: float = 47.0
    gimbal_pitch_deg: float = -35.0  # Degrees from horizon (negative = looking down)
    gimbal_yaw_offset_deg: float = 0.0
    stabilized_gimbal: bool = True  # True if 2/3-axis gimbal stabilizes roll & pitch


@dataclass
class MavlinkConfig:
    connection_string: str = "udp:127.0.0.1:14550"  # e.g., "COM3", "/dev/ttyUSB0", "udp:127.0.0.1:14550"
    baud: int = 57600  # Standard SiK telemetry radio baud rate (use 115200/921600 for USB/companion UART)
    source_system: int = 245  # Distinct from MissionPlanner/QGC (255) to coexist cleanly on telemetry link
    source_component: int = 191  # MAV_COMP_ID_ONBOARD_COMPUTER
    telemetry_rate_hz: int = 8
    heartbeat_timeout_s: float = 2.5
    connect_timeout_s: float = 8.0
    mock: bool = False
    mock_initial_lat: float = 28.613900
    mock_initial_lon: float = 77.209000
    mock_initial_alt_m: float = 18.0
    mock_initial_yaw_deg: float = 35.0


@dataclass
class ControlConfig:
    mode: str = "yaw_only"  # "yaw_only" or "yaw_and_position"
    engage_on_start: bool = False  # Always start in safe OBSERVE_ONLY mode by default
    require_guided_mode: bool = True  # Only transmit commands when ArduPilot is ARMED + GUIDED
    command_rate_hz: float = 10.0

    # Image-space setpoint & deadbands (normalized coordinates in [-1.0, +1.0])
    deadband_x: float = 0.06
    deadband_y: float = 0.08
    desired_norm_y: float = 0.05  # Keep target feet/center slightly below horizon center
    desired_ground_distance_m: float = 18.0
    desired_bbox_height_ratio: float = 0.18
    use_geo_distance_hold: bool = True

    # PD / P Visual Servoing Gains
    kp_yaw: float = 26.0  # deg/s per unit normalized horizontal error
    kd_yaw: float = 3.5   # deg/s damping per unit normalized horizontal velocity
    kp_forward_geo: float = 0.18  # m/s per meter ground distance error
    kp_forward_img: float = 2.2   # m/s per unit normalized vertical/size error
    kp_lateral: float = 0.45      # m/s per unit normalized horizontal error (used in yaw_and_position)

    # Strict Safety Limits
    max_yaw_rate_deg_s: float = 20.0
    max_forward_speed_m_s: float = 1.5
    max_lateral_speed_m_s: float = 1.0
    max_accel_m_s2: float = 1.0
    max_yaw_accel_deg_s2: float = 35.0
    min_altitude_m: float = 2.5
    max_altitude_m: float = 80.0
    max_excursion_m: float = 50.0  # Max horizontal drift from FOLLOW engagement origin
    min_gps_fix_type: int = 3      # 3D GPS Fix required for position velocity commands
    coasting_timeout_s: float = 1.5


@dataclass
class OutputConfig:
    output_dir: str = "outputs"
    session_name: Optional[str] = None
    record_video: bool = True
    log_observations_csv: bool = True
    log_tracks_json: bool = True
    display_hud: bool = True


@dataclass
class AppConfig:
    video: VideoConfig = field(default_factory=VideoConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    camera_geometry: CameraGeometryConfig = field(default_factory=CameraGeometryConfig)
    mavlink: MavlinkConfig = field(default_factory=MavlinkConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        """Enforce hard safety invariants on configuration parameters."""
        if self.control.mode not in ("yaw_only", "yaw_and_position"):
            raise ValueError(f"Unsupported control.mode: {self.control.mode}")
        if self.tracker.backend not in ("botsort", "bytetrack", "deepsort_kalman", "detect_only"):
            raise ValueError(f"Unsupported tracker.backend: {self.tracker.backend}")
        if not (0.0 < self.control.max_yaw_rate_deg_s <= 60.0):
            raise ValueError("max_yaw_rate_deg_s must be in (0, 60] deg/s for bounded demonstration safety.")
        if not (0.0 <= self.control.max_forward_speed_m_s <= 5.0):
            raise ValueError("max_forward_speed_m_s must be in [0, 5.0] m/s for bounded demonstration safety.")
        if not (0.0 <= self.control.max_lateral_speed_m_s <= 5.0):
            raise ValueError("max_lateral_speed_m_s must be in [0, 5.0] m/s for bounded demonstration safety.")
        if self.control.min_altitude_m >= self.control.max_altitude_m:
            raise ValueError("min_altitude_m must be strictly less than max_altitude_m.")
        if self.control.max_excursion_m <= 0.0:
            raise ValueError("max_excursion_m must be positive.")
        if not (1.0 <= self.camera_geometry.hfov_deg < 175.0):
            raise ValueError("camera_geometry.hfov_deg must be in [1, 175).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if hasattr(instance, key) and value is not None:
            setattr(instance, key, value)


def load_config(path: Optional[str | Path] = None) -> AppConfig:
    """Load AppConfig from a YAML file (or defaults if None)."""
    cfg = AppConfig()
    if path is not None:
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if isinstance(raw.get("video"), dict):
            _merge_dataclass(cfg.video, raw["video"])
        if isinstance(raw.get("detector"), dict):
            _merge_dataclass(cfg.detector, raw["detector"])
        if isinstance(raw.get("tracker"), dict):
            _merge_dataclass(cfg.tracker, raw["tracker"])
        if isinstance(raw.get("camera_geometry"), dict):
            _merge_dataclass(cfg.camera_geometry, raw["camera_geometry"])
        if isinstance(raw.get("mavlink"), dict):
            _merge_dataclass(cfg.mavlink, raw["mavlink"])
        if isinstance(raw.get("control"), dict):
            _merge_dataclass(cfg.control, raw["control"])
        if isinstance(raw.get("output"), dict):
            _merge_dataclass(cfg.output, raw["output"])
    cfg.validate()
    return cfg
