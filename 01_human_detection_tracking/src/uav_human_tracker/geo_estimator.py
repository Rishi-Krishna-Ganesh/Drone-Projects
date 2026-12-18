"""Camera pinhole geometry + UAV telemetry ground-plane ray projection (FRD -> NED -> WGS84)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

from .ardupilot_mavlink import EARTH_RADIUS_M, TelemetrySnapshot
from .config import CameraGeometryConfig


@dataclass(frozen=True)
class GroundEstimate:
    """Ground-relative position estimate of a detected human target."""

    valid: bool = False
    north_offset_m: float = 0.0
    east_offset_m: float = 0.0
    horizontal_distance_m: float = 0.0
    slant_range_m: float = 0.0
    bearing_deg: float = 0.0
    target_lat: Optional[float] = None
    target_lon: Optional[float] = None


def offset_latlon_by_ned(
    origin_lat: float,
    origin_lon: float,
    north_m: float,
    east_m: float,
) -> Tuple[float, float]:
    """Convert local tangent plane (North, East) meter offsets into WGS84 (lat, lon)."""
    dlat = math.degrees(north_m / EARTH_RADIUS_M)
    cos_lat = max(1e-6, math.cos(math.radians(origin_lat)))
    dlon = math.degrees(east_m / (EARTH_RADIUS_M * cos_lat))
    return origin_lat + dlat, origin_lon + dlon


def ned_distance_between_latlon(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> Tuple[float, float, float]:
    """Return (north_m, east_m, horizontal_dist_m) from (lat1, lon1) to (lat2, lon2)."""
    north_m = math.radians(lat2 - lat1) * EARTH_RADIUS_M
    cos_lat = max(1e-6, math.cos(math.radians(0.5 * (lat1 + lat2))))
    east_m = math.radians(lon2 - lon1) * EARTH_RADIUS_M * cos_lat
    return north_m, east_m, math.hypot(north_m, east_m)


def _euler_zyx_ned_from_frd(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Aerospace ZYX rotation matrix mapping FRD camera/body vectors into NED."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


class GroundGeoEstimator:
    """Projects image-space person footpoints onto the local ground plane using UAV telemetry."""

    def __init__(self, config: CameraGeometryConfig) -> None:
        self.cfg = config

    def estimate_target_ground_position(
        self,
        foot_pixel_xy: Tuple[float, float],
        frame_width: int,
        frame_height: int,
        telemetry: TelemetrySnapshot,
    ) -> GroundEstimate:
        """Intersect pixel ray with flat local ground plane at ``alt_rel_m`` below UAV."""
        alt_m = telemetry.alt_rel_m
        if alt_m < 0.5 or frame_width <= 0 or frame_height <= 0:
            return GroundEstimate(valid=False)

        u, v = foot_pixel_xy
        cx = 0.5 * frame_width
        cy = 0.5 * frame_height

        fx = (0.5 * frame_width) / math.tan(math.radians(0.5 * self.cfg.hfov_deg))
        fy = (0.5 * frame_height) / math.tan(math.radians(0.5 * self.cfg.vfov_deg))

        # Camera ray in FRD frame (+X optical forward, +Y image right, +Z image down)
        ray_cam = np.array([1.0, (u - cx) / fx, (v - cy) / fy], dtype=np.float64)
        ray_cam /= max(1e-9, float(np.linalg.norm(ray_cam)))

        gimbal_pitch = (
            telemetry.gimbal_pitch_deg
            if telemetry.gimbal_pitch_deg is not None
            else self.cfg.gimbal_pitch_deg
        )

        if self.cfg.stabilized_gimbal:
            # 2/3-axis gimbal stabilizes roll & pitch relative to horizon; heading follows drone yaw + offset
            cam_roll_deg = 0.0
            cam_pitch_deg = gimbal_pitch
        else:
            # Fixed frame-mounted camera inherits UAV roll and pitch
            cam_roll_deg = telemetry.roll_deg
            cam_pitch_deg = telemetry.pitch_deg + gimbal_pitch

        cam_yaw_deg = (telemetry.yaw_deg + self.cfg.gimbal_yaw_offset_deg) % 360.0

        R = _euler_zyx_ned_from_frd(
            math.radians(cam_roll_deg),
            math.radians(cam_pitch_deg),
            math.radians(cam_yaw_deg),
        )
        ray_ned = R @ ray_cam

        # Ray must point below horizon (Down component > ~2 deg) for stable ground intersection
        down_comp = float(ray_ned[2])
        if down_comp <= 0.035:
            return GroundEstimate(valid=False)

        slant_range_m = alt_m / down_comp
        # Reject extreme near-horizon grazing projections (>350 m)
        if slant_range_m > 350.0:
            return GroundEstimate(valid=False)

        north_m = slant_range_m * float(ray_ned[0])
        east_m = slant_range_m * float(ray_ned[1])
        horiz_m = math.hypot(north_m, east_m)
        bearing_deg = math.degrees(math.atan2(east_m, north_m)) % 360.0

        target_lat: Optional[float] = None
        target_lon: Optional[float] = None
        if telemetry.has_valid_gps:
            target_lat, target_lon = offset_latlon_by_ned(
                telemetry.lat,
                telemetry.lon,
                north_m,
                east_m,
            )

        return GroundEstimate(
            valid=True,
            north_offset_m=north_m,
            east_offset_m=east_m,
            horizontal_distance_m=horiz_m,
            slant_range_m=slant_range_m,
            bearing_deg=bearing_deg,
            target_lat=target_lat,
            target_lon=target_lon,
        )
