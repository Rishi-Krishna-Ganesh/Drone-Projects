"""Traffic analytics engine: duplicate-free line crossing, polygonal occupancy/queues, turning movements & trajectory clustering."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .ardupilot_mavlink import TelemetrySnapshot
from .config import AnalyticsConfig
from .geo_projection import AerialGeoProjector, shortest_angle_diff_deg
from .vehicle_tracker import CANONICAL_VEHICLE_CATEGORIES, CompletedTrajectory, TrackedVehicle


def _cross_2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def segments_intersect_directed(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
) -> Optional[str]:
    """Check if motion vector (a1 -> a2) crosses counting line segment (b1 -> b2).

    Returns:
        "FORWARD" if crossing left-to-right of (b1 -> b2),
        "REVERSE" if crossing right-to-left,
        or None if segments do not intersect.
    """
    if math.hypot(a2[0] - a1[0], a2[1] - a1[1]) < 1e-4:
        return None

    r_x, r_y = a2[0] - a1[0], a2[1] - a1[1]
    s_x, s_y = b2[0] - b1[0], b2[1] - b1[1]
    rxs = _cross_2d(r_x, r_y, s_x, s_y)
    if abs(rxs) < 1e-8:
        return None  # Parallel or collinear

    qp_x, qp_y = b1[0] - a1[0], b1[1] - a1[1]
    t = _cross_2d(qp_x, qp_y, s_x, s_y) / rxs
    u = _cross_2d(qp_x, qp_y, r_x, r_y) / rxs

    # Include end-point [0 < t <= 1.0] and [0 <= u <= 1.0] so exact boundary hits never slip between frames
    if 0.0 < t <= 1.0 and -0.01 <= u <= 1.01:
        # Direction relative to line vector (b1 -> b2)
        side = _cross_2d(s_x, s_y, r_x, r_y)
        return "FORWARD" if side >= 0.0 else "REVERSE"
    return None


@dataclass(frozen=True)
class LineCrossingEvent:
    timestamp: float
    iso_utc: str
    line_name: str
    direction: str  # "FORWARD" or "REVERSE"
    track_id: int
    category: str
    speed_kmh: float
    pixel_xy: Tuple[float, float]
    lat: Optional[float] = None
    lon: Optional[float] = None


@dataclass
class LineCounterStatus:
    name: str
    p1_px: Tuple[int, int]
    p2_px: Tuple[int, int]
    total_count: int = 0
    forward_count: int = 0
    reverse_count: int = 0
    counts_by_class: Dict[str, int] = field(default_factory=lambda: {c: 0 for c in CANONICAL_VEHICLE_CATEGORIES})
    last_trigger_ts: float = -1e9


@dataclass
class ZoneMetrics:
    name: str
    polygon_px: np.ndarray  # Shape (N, 2) int32
    vehicle_count: int
    queued_count: int
    queue_length_m: float
    occupancy_pct: float
    density_veh_per_1000m2: float
    avg_speed_kmh: float
    congestion_level: str  # "FREE_FLOW", "MODERATE", "HEAVY", "GRIDLOCK"
    counts_by_class: Dict[str, int]


@dataclass(frozen=True)
class TurningRecord:
    track_id: int
    category: str
    origin_leg: str
    dest_leg: str
    movement: str  # "STRAIGHT", "LEFT_TURN", "RIGHT_TURN", "U_TURN"
    turn_angle_deg: float
    avg_speed_kmh: float


@dataclass(frozen=True)
class TimeSeriesSample:
    elapsed_s: float
    iso_utc: str
    active_vehicles: int
    cumulative_line_counts: int
    rolling_flow_veh_per_min: float
    mean_speed_kmh: float
    peak_zone_occupancy_pct: float
    peak_queue_length_m: float
    total_queued_vehicles: int
    overall_congestion: str


@dataclass(frozen=True)
class TrajectoryClusterSummary:
    cluster_id: int
    member_count: int
    dominant_movement: str
    origin_to_dest: str
    avg_speed_kmh: float
    representative_path_norm: List[List[float]]


class TrafficAnalyticsEngine:
    """Computes vehicle counts by class, line crossings, ROI congestion/queues, turns, and trajectory clusters."""

    def __init__(
        self,
        config: AnalyticsConfig,
        min_track_age_for_count: int = 2,
    ) -> None:
        self.cfg = config
        self.min_track_age = min_track_age_for_count

        # Deduplication & totals
        self._counted_line_pairs: set[Tuple[str, int]] = set()
        self._unique_seen_by_class: Dict[str, set[int]] = {c: set() for c in CANONICAL_VEHICLE_CATEGORIES}
        self._counted_unique_by_class: Dict[str, set[int]] = {c: set() for c in CANONICAL_VEHICLE_CATEGORIES}

        self._line_totals: Dict[str, Dict[str, Any]] = {
            spec.name: {
                "total": 0,
                "forward": 0,
                "reverse": 0,
                "by_class": {c: 0 for c in CANONICAL_VEHICLE_CATEGORIES},
                "last_ts": -1e9,
            }
            for spec in config.counting_lines
        }

        self.crossing_events: List[LineCrossingEvent] = []
        self._recent_crossing_timestamps: Deque[float] = deque()

        self.turning_records: List[TurningRecord] = []
        self._completed_trajectories: List[CompletedTrajectory] = []
        self.timeseries: List[TimeSeriesSample] = []

        self._start_ts: Optional[float] = None
        self._last_ts_sample: float = -1e9

    def update(
        self,
        vehicles: Sequence[TrackedVehicle],
        newly_completed: Sequence[CompletedTrajectory],
        frame_width: int,
        frame_height: int,
        gsd_m_per_px: float,
        geo_projector: AerialGeoProjector,
        telemetry: TelemetrySnapshot,
        timestamp: float,
    ) -> Tuple[List[LineCounterStatus], List[ZoneMetrics], str, float]:
        """Run one frame of traffic analytics.

        Returns:
            (line_statuses, zone_metrics, overall_congestion_level, rolling_flow_veh_per_min)
        """
        if self._start_ts is None:
            self._start_ts = timestamp

        iso_utc = datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat(timespec="milliseconds")

        for v in vehicles:
            self._unique_seen_by_class.setdefault(v.category, set()).add(v.track_id)

        # 1. Virtual Line-Crossing Detection (strictly duplicate-free per (line, track_id))
        line_statuses: List[LineCounterStatus] = []
        for spec in self.cfg.counting_lines:
            p1 = (spec.p1_norm[0] * frame_width, spec.p1_norm[1] * frame_height)
            p2 = (spec.p2_norm[0] * frame_width, spec.p2_norm[1] * frame_height)
            st = self._line_totals[spec.name]

            for veh in vehicles:
                if veh.age_frames < self.min_track_age:
                    continue
                pair_key = (spec.name, veh.track_id)
                if pair_key in self._counted_line_pairs:
                    continue

                direction = segments_intersect_directed(veh.prev_center_px, veh.center_px, p1, p2)
                if direction is not None:
                    self._counted_line_pairs.add(pair_key)
                    self._counted_unique_by_class.setdefault(veh.category, set()).add(veh.track_id)

                    st["total"] += 1
                    if direction == "FORWARD":
                        st["forward"] += 1
                    else:
                        st["reverse"] += 1
                    st["by_class"][veh.category] = st["by_class"].get(veh.category, 0) + 1
                    st["last_ts"] = timestamp

                    geo_pt = geo_projector.pixel_to_ground(veh.center_px, frame_width, frame_height, telemetry)
                    evt = LineCrossingEvent(
                        timestamp=timestamp,
                        iso_utc=iso_utc,
                        line_name=spec.name,
                        direction=direction,
                        track_id=veh.track_id,
                        category=veh.category,
                        speed_kmh=round(veh.speed_kmh, 2),
                        pixel_xy=(round(veh.center_px[0], 1), round(veh.center_px[1], 1)),
                        lat=geo_pt.lat if geo_pt.valid else None,
                        lon=geo_pt.lon if geo_pt.valid else None,
                    )
                    self.crossing_events.append(evt)
                    self._recent_crossing_timestamps.append(timestamp)

            line_statuses.append(
                LineCounterStatus(
                    name=spec.name,
                    p1_px=(int(round(p1[0])), int(round(p1[1]))),
                    p2_px=(int(round(p2[0])), int(round(p2[1]))),
                    total_count=st["total"],
                    forward_count=st["forward"],
                    reverse_count=st["reverse"],
                    counts_by_class=dict(st["by_class"]),
                    last_trigger_ts=st["last_ts"],
                )
            )

        # Rolling traffic flow rate (vehicles / minute)
        win_s = max(5.0, self.cfg.rolling_flow_window_s)
        while self._recent_crossing_timestamps and (timestamp - self._recent_crossing_timestamps[0]) > win_s:
            self._recent_crossing_timestamps.popleft()
        eff_window = max(2.0, min(win_s, timestamp - self._start_ts + 0.5))
        rolling_flow_vpm = (len(self._recent_crossing_timestamps) / eff_window) * 60.0

        # 2. Polygonal Road Zones: Occupancy, Density, Queue Length & Congestion
        zone_metrics: List[ZoneMetrics] = []
        for poly_spec in self.cfg.road_polygons:
            pts_px = np.array(
                [[int(round(pt[0] * frame_width)), int(round(pt[1] * frame_height))] for pt in poly_spec.points_norm],
                dtype=np.int32,
            )
            poly_area_px = max(1.0, float(cv2.contourArea(pts_px)))
            poly_area_m2 = max(1.0, poly_area_px * (gsd_m_per_px ** 2))

            inside_vehs: List[TrackedVehicle] = []
            for veh in vehicles:
                if cv2.pointPolygonTest(pts_px, (float(veh.center_px[0]), float(veh.center_px[1])), False) >= 0:
                    inside_vehs.append(veh)

            veh_box_area_sum = sum(
                max(0.0, (v.bbox_xyxy[2] - v.bbox_xyxy[0]) * (v.bbox_xyxy[3] - v.bbox_xyxy[1]))
                for v in inside_vehs
            )
            occupancy_pct = min(100.0, 100.0 * veh_box_area_sum / poly_area_px)
            density_per_1000m2 = (len(inside_vehs) / poly_area_m2) * 1000.0

            queued = [v for v in inside_vehs if v.is_queued]
            queue_len_m = self._estimate_queue_length_m(queued, gsd_m_per_px)
            avg_spd = float(np.mean([v.speed_kmh for v in inside_vehs])) if inside_vehs else 0.0

            by_cls = {c: 0 for c in CANONICAL_VEHICLE_CATEGORIES}
            for v in inside_vehs:
                by_cls[v.category] = by_cls.get(v.category, 0) + 1

            cong = self._classify_congestion(occupancy_pct, len(queued), avg_spd, len(inside_vehs))
            zone_metrics.append(
                ZoneMetrics(
                    name=poly_spec.name,
                    polygon_px=pts_px,
                    vehicle_count=len(inside_vehs),
                    queued_count=len(queued),
                    queue_length_m=queue_len_m,
                    occupancy_pct=occupancy_pct,
                    density_veh_per_1000m2=density_per_1000m2,
                    avg_speed_kmh=avg_spd,
                    congestion_level=cong,
                    counts_by_class=by_cls,
                )
            )

        # 3. Turning Movements for newly completed vehicle trajectories
        for comp in newly_completed:
            self._completed_trajectories.append(comp)
            turn_rec = self._classify_turning_movement(comp)
            if turn_rec is not None:
                self.turning_records.append(turn_rec)

        # Overall scene congestion indicator (worst active road zone)
        rank = {"FREE_FLOW": 0, "MODERATE": 1, "HEAVY": 2, "GRIDLOCK": 3}
        overall_cong = "FREE_FLOW"
        for zm in zone_metrics:
            if rank.get(zm.congestion_level, 0) > rank[overall_cong]:
                overall_cong = zm.congestion_level

        # 4. Periodic Time-Series Snapshot
        if (timestamp - self._last_ts_sample) >= self.cfg.timeseries_sample_period_s:
            self._last_ts_sample = timestamp
            mean_spd_all = float(np.mean([v.speed_kmh for v in vehicles])) if vehicles else 0.0
            peak_occ = max((z.occupancy_pct for z in zone_metrics), default=0.0)
            peak_q_m = max((z.queue_length_m for z in zone_metrics), default=0.0)
            tot_q = sum(1 for v in vehicles if v.is_queued)

            self.timeseries.append(
                TimeSeriesSample(
                    elapsed_s=round(timestamp - self._start_ts, 2),
                    iso_utc=iso_utc,
                    active_vehicles=len(vehicles),
                    cumulative_line_counts=len(self.crossing_events),
                    rolling_flow_veh_per_min=round(rolling_flow_vpm, 2),
                    mean_speed_kmh=round(mean_spd_all, 2),
                    peak_zone_occupancy_pct=round(peak_occ, 2),
                    peak_queue_length_m=round(peak_q_m, 2),
                    total_queued_vehicles=tot_q,
                    overall_congestion=overall_cong,
                )
            )

        return line_statuses, zone_metrics, overall_cong, rolling_flow_vpm

    def ingest_final_trajectories(self, remaining: Sequence[CompletedTrajectory]) -> None:
        for comp in remaining:
            self._completed_trajectories.append(comp)
            turn_rec = self._classify_turning_movement(comp)
            if turn_rec is not None:
                self.turning_records.append(turn_rec)

    @staticmethod
    def _estimate_queue_length_m(queued: Sequence[TrackedVehicle], gsd_m_per_px: float) -> float:
        if not queued:
            return 0.0
        if len(queued) == 1:
            b = queued[0].bbox_xyxy
            return max(b[2] - b[0], b[3] - b[1]) * gsd_m_per_px

        max_span_px = 0.0
        avg_len_px = float(
            np.mean([max(v.bbox_xyxy[2] - v.bbox_xyxy[0], v.bbox_xyxy[3] - v.bbox_xyxy[1]) for v in queued])
        )
        for i in range(len(queued)):
            for j in range(i + 1, len(queued)):
                d = math.hypot(
                    queued[i].center_px[0] - queued[j].center_px[0],
                    queued[i].center_px[1] - queued[j].center_px[1],
                )
                if d > max_span_px:
                    max_span_px = d
        return (max_span_px + avg_len_px) * gsd_m_per_px

    def _classify_congestion(
        self,
        occupancy_pct: float,
        queued_count: int,
        avg_speed_kmh: float,
        vehicle_count: int,
    ) -> str:
        if vehicle_count == 0:
            return "FREE_FLOW"
        if occupancy_pct >= self.cfg.congestion_gridlock_occ_pct or (queued_count >= 5 and avg_speed_kmh < 4.0):
            return "GRIDLOCK"
        if occupancy_pct >= self.cfg.congestion_heavy_occ_pct or queued_count >= 3:
            return "HEAVY"
        if occupancy_pct >= self.cfg.congestion_moderate_occ_pct or queued_count >= 1:
            return "MODERATE"
        return "FREE_FLOW"

    def _classify_turning_movement(self, comp: CompletedTrajectory) -> Optional[TurningRecord]:
        pts = comp.points_norm
        if len(pts) < 6:
            return None
        net_disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        if net_disp < 0.12:
            return None  # Too short to traverse an approach/exit leg meaningfully

        k = max(2, min(8, len(pts) // 4))
        v_in_x, v_in_y = pts[k][0] - pts[0][0], pts[k][1] - pts[0][1]
        v_out_x, v_out_y = pts[-1][0] - pts[-1 - k][0], pts[-1][1] - pts[-1 - k][1]

        if math.hypot(v_in_x, v_in_y) < 1e-4 or math.hypot(v_out_x, v_out_y) < 1e-4:
            return None

        ang_in = math.degrees(math.atan2(v_in_y, v_in_x)) % 360.0
        ang_out = math.degrees(math.atan2(v_out_y, v_out_x)) % 360.0
        delta = shortest_angle_diff_deg(ang_out, ang_in)

        # In image frame (+X right/East, +Y down/South):
        # Clockwise deflection (delta > 0) = RIGHT_TURN; Counter-clockwise (delta < 0) = LEFT_TURN
        if abs(delta) >= self.cfg.uturn_angle_deg:
            movement = "U_TURN"
        elif delta >= self.cfg.min_turn_angle_deg:
            movement = "RIGHT_TURN"
        elif delta <= -self.cfg.min_turn_angle_deg:
            movement = "LEFT_TURN"
        else:
            movement = "STRAIGHT"

        origin_leg = self._point_to_cardinal_leg(pts[0])
        dest_leg = self._point_to_cardinal_leg(pts[-1])

        return TurningRecord(
            track_id=comp.track_id,
            category=comp.category,
            origin_leg=origin_leg,
            dest_leg=dest_leg,
            movement=movement,
            turn_angle_deg=round(delta, 1),
            avg_speed_kmh=round(comp.avg_speed_kmh, 2),
        )

    @staticmethod
    def _point_to_cardinal_leg(pt_norm: Tuple[float, float]) -> str:
        dx = pt_norm[0] - 0.5
        dy = pt_norm[1] - 0.5
        if abs(dx) >= abs(dy):
            return "EAST" if dx >= 0 else "WEST"
        return "SOUTH" if dy >= 0 else "NORTH"

    # ------------------------------------------------------------------
    # Trajectory Clustering & Summary Aggregators
    # ------------------------------------------------------------------

    def cluster_trajectories(self, num_waypoints: int = 12) -> List[TrajectoryClusterSummary]:
        """Cluster completed vehicle paths into dominant traffic streams using hierarchical linkage."""
        valid = [
            c
            for c in self._completed_trajectories
            if len(c.points_norm) >= 6
            and math.hypot(c.points_norm[-1][0] - c.points_norm[0][0], c.points_norm[-1][1] - c.points_norm[0][1]) >= 0.12
        ]
        if not valid:
            return []

        resampled: List[np.ndarray] = []
        for comp in valid:
            arr = np.array(comp.points_norm, dtype=np.float64)
            diffs = np.diff(arr, axis=0)
            seg_d = np.hypot(diffs[:, 0], diffs[:, 1])
            cum_d = np.concatenate([[0.0], np.cumsum(seg_d)])
            total_d = max(1e-6, float(cum_d[-1]))
            target_d = np.linspace(0.0, total_d, num_waypoints)
            xs = np.interp(target_d, cum_d, arr[:, 0])
            ys = np.interp(target_d, cum_d, arr[:, 1])
            resampled.append(np.stack([xs, ys], axis=1))

        feat_matrix = np.array([r.flatten() for r in resampled], dtype=np.float64)
        k_clusters = min(self.cfg.max_trajectory_clusters, len(valid))

        if len(valid) == 1 or k_clusters <= 1:
            labels = np.ones(len(valid), dtype=int)
        else:
            Z = linkage(feat_matrix, method="ward")
            labels = fcluster(Z, t=k_clusters, criterion="maxclust")

        turn_by_tid = {t.track_id: t for t in self.turning_records}
        summaries: List[TrajectoryClusterSummary] = []

        for cid in sorted(set(int(x) for x in labels)):
            idxs = [i for i, lbl in enumerate(labels) if int(lbl) == cid]
            if not idxs:
                continue
            mean_path = np.mean([resampled[i] for i in idxs], axis=0)
            avg_spd = float(np.mean([valid[i].avg_speed_kmh for i in idxs]))

            moves = Counter()
            od_pairs = Counter()
            for i in idxs:
                tr = turn_by_tid.get(valid[i].track_id)
                if tr is not None:
                    moves[tr.movement] += 1
                    od_pairs[f"{tr.origin_leg} -> {tr.dest_leg}"] += 1

            dom_move = moves.most_common(1)[0][0] if moves else "STRAIGHT"
            dom_od = od_pairs.most_common(1)[0][0] if od_pairs else "CORRIDOR"

            summaries.append(
                TrajectoryClusterSummary(
                    cluster_id=cid,
                    member_count=len(idxs),
                    dominant_movement=dom_move,
                    origin_to_dest=dom_od,
                    avg_speed_kmh=round(avg_spd, 2),
                    representative_path_norm=[[round(float(px), 4), round(float(py), 4)] for px, py in mean_path],
                )
            )

        summaries.sort(key=lambda s: s.member_count, reverse=True)
        return summaries

    def unique_detected_counts_by_class(self) -> Dict[str, int]:
        return {c: len(ids) for c, ids in self._unique_seen_by_class.items()}

    def unique_line_crossed_counts_by_class(self) -> Dict[str, int]:
        return {c: len(ids) for c, ids in self._counted_unique_by_class.items()}

    def turning_summary_counts(self) -> Dict[str, int]:
        counts = {"STRAIGHT": 0, "LEFT_TURN": 0, "RIGHT_TURN": 0, "U_TURN": 0}
        for tr in self.turning_records:
            counts[tr.movement] = counts.get(tr.movement, 0) + 1
        return counts
