"""Near-nadir camera Ground Sample Distance (GSD) and WGS84 ray projection for traffic analytics & QGIS."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

from .ardupilot_mavlink import EARTH_RADIUS_M, TelemetrySnapshot
from .config import CameraGeometryConfig


@dataclass(frozen=True)
class GeoPoint:
    valid: bool = False
    north_m: float = 0.0
    east_m: float = 0.0
    lat: Optional[float] = None
    lon: Optional[float] = None


def offset_latlon_by_ned(
    origin_lat: float,
    origin_lon: float,
    north_m: float,
    east_m: float,
) -> Tuple[float, float]:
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
    """Return (north_m, east_m, horiz_dist_m) from point 1 to point 2."""
    north_m = math.radians(lat2 - lat1) * EARTH_RADIUS_M
    cos_lat = max(1e-6, math.cos(math.radians(0.5 * (lat1 + lat2))))
    east_m = math.radians(lon2 - lon1) * EARTH_RADIUS_M * cos_lat
    return north_m, east_m, math.hypot(north_m, east_m)


def shortest_angle_diff_deg(target_deg: float, current_deg: float) -> float:
    """Signed shortest angle difference in [-180, +180] degrees."""
    diff = (target_deg - current_deg + 180.0) % 360.0 - 180.0
    return diff


def _euler_zyx_ned_from_frd(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


class AerialGeoProjector:
    """Computes meters-per-pixel GSD and projects image pixels/polygons onto WGS84 coordinates."""

    def __init__(self, config: CameraGeometryConfig) -> None:
        self.cfg = config

    def compute_gsd_m_per_px(self, frame_width: int, telemetry: TelemetrySnapshot) -> float:
        """Compute approximate horizontal Ground Sample Distance (meters/pixel) at image center."""
        alt_m = telemetry.alt_rel_m if telemetry.alt_rel_m >= 1.0 else 40.0
        if frame_width <= 0:
            return 0.05
        pitch_deg = (
            telemetry.gimbal_pitch_deg
            if telemetry.gimbal_pitch_deg is not None
            else self.cfg.gimbal_pitch_deg
        )
        # Depression angle below horizon (90 deg = pure nadir)
        depr_rad = math.radians(max(15.0, min(90.0, -pitch_deg)))
        slant_center = alt_m / math.sin(depr_rad)
        ground_width_m = 2.0 * slant_center * math.tan(math.radians(0.5 * self.cfg.hfov_deg))
        return ground_width_m / float(frame_width)

    def pixel_to_ground(
        self,
        pixel_xy: Tuple[float, float],
        frame_width: int,
        frame_height: int,
        telemetry: TelemetrySnapshot,
    ) -> GeoPoint:
        alt_m = telemetry.alt_rel_m
        if alt_m < 0.5 or frame_width <= 0 or frame_height <= 0:
            return GeoPoint(valid=False)

        u, v = pixel_xy
        cx, cy = 0.5 * frame_width, 0.5 * frame_height
        fx = (0.5 * frame_width) / math.tan(math.radians(0.5 * self.cfg.hfov_deg))
        fy = (0.5 * frame_height) / math.tan(math.radians(0.5 * self.cfg.vfov_deg))

        ray_cam = np.array([1.0, (u - cx) / fx, (v - cy) / fy], dtype=np.float64)
        ray_cam /= max(1e-9, float(np.linalg.norm(ray_cam)))

        gimbal_pitch = (
            telemetry.gimbal_pitch_deg
            if telemetry.gimbal_pitch_deg is not None
            else self.cfg.gimbal_pitch_deg
        )
        cam_roll = 0.0 if self.cfg.stabilized_gimbal else telemetry.roll_deg
        cam_pitch = gimbal_pitch if self.cfg.stabilized_gimbal else (telemetry.pitch_deg + gimbal_pitch)
        cam_yaw = (telemetry.yaw_deg + self.cfg.gimbal_yaw_offset_deg) % 360.0

        R = _euler_zyx_ned_from_frd(
            math.radians(cam_roll),
            math.radians(cam_pitch),
            math.radians(cam_yaw),
        )
        ray_ned = R @ ray_cam

        down = float(ray_ned[2])
        if down <= 0.05:
            return GeoPoint(valid=False)

        slant = alt_m / down
        if slant > 500.0:
            return GeoPoint(valid=False)

        north_m = slant * float(ray_ned[0])
        east_m = slant * float(ray_ned[1])

        lat, lon = (None, None)
        if telemetry.has_valid_gps:
            lat, lon = offset_latlon_by_ned(telemetry.lat, telemetry.lon, north_m, east_m)

        return GeoPoint(valid=True, north_m=north_m, east_m=east_m, lat=lat, lon=lon)
