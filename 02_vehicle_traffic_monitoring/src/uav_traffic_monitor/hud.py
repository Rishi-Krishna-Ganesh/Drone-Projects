"""Aerial traffic monitoring HUD renderer with interactive line drawing, ROI congestion overlays, and telemetry."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ardupilot_mavlink import TelemetrySnapshot
from .config import StationControlConfig
from .station_controller import StationControlDecision
from .traffic_analytics import LineCounterStatus, ZoneMetrics
from .vehicle_tracker import TrackedVehicle

FONT = cv2.FONT_HERSHEY_SIMPLEX

CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "car": (235, 215, 55),
    "bus": (40, 195, 255),
    "truck": (55, 130, 255),
    "motorcycle": (120, 245, 95),
    "van": (235, 130, 215),
    "other_vehicle": (195, 195, 195),
}

CONGESTION_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "FREE_FLOW": (85, 215, 95),
    "MODERATE": (55, 205, 245),
    "HEAVY": (45, 130, 250),
    "GRIDLOCK": (55, 55, 245),
}


def _draw_panel(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bg_bgr: Tuple[int, int, int] = (16, 20, 24),
    alpha: float = 0.75,
    border_bgr: Optional[Tuple[int, int, int]] = (65, 80, 90),
) -> None:
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, bg_bgr)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
    if border_bgr is not None:
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), border_bgr, 1)


class TrafficHUD:
    """Renders road zone polygons, counting lines, multi-class vehicles, traffic KPIs, and ArduPilot status."""

    WINDOW_NAME = "UAV Aerial Vehicle Detection, Traffic Monitoring & ArduPilot Control"

    def __init__(self, station_cfg: StationControlConfig, enable_window: bool = True) -> None:
        self.station_cfg = station_cfg
        self.enable_window = enable_window
        self._window_initialized = False

        # Interactive custom counting-line drawing state (`L` key + 2 left clicks)
        self.line_draw_armed: bool = False
        self._line_first_pt: Optional[Tuple[int, int]] = None
        self._completed_new_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None

    def setup_window(self) -> None:
        if not self.enable_window or self._window_initialized:
            return
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        self._window_initialized = True

    def arm_custom_line_draw(self) -> None:
        self.line_draw_armed = True
        self._line_first_pt = None

    def pop_new_custom_line(self) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
        res = self._completed_new_line
        self._completed_new_line = None
        return res

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and self.line_draw_armed:
            if self._line_first_pt is None:
                self._line_first_pt = (int(x), int(y))
            else:
                self._completed_new_line = (self._line_first_pt, (int(x), int(y)))
                self._line_first_pt = None
                self.line_draw_armed = False

    def render(
        self,
        frame_bgr: np.ndarray,
        vehicles: Sequence[TrackedVehicle],
        line_statuses: Sequence[LineCounterStatus],
        zone_metrics: Sequence[ZoneMetrics],
        class_counts: Dict[str, int],
        turning_counts: Dict[str, int],
        overall_congestion: str,
        rolling_flow_vpm: float,
        gsd_m_per_px: float,
        telemetry: TelemetrySnapshot,
        station_ctrl: StationControlDecision,
        now_ts: float,
        fps: float,
        is_recording: bool,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        # 1. Translucent Polygonal Road / Queue Regions
        poly_layer = canvas.copy()
        for zm in zone_metrics:
            zcol = CONGESTION_COLORS_BGR.get(zm.congestion_level, (85, 215, 95))
            cv2.fillPoly(poly_layer, [zm.polygon_px], zcol)
        cv2.addWeighted(poly_layer, 0.14, canvas, 0.86, 0.0, dst=canvas)

        for zm in zone_metrics:
            zcol = CONGESTION_COLORS_BGR.get(zm.congestion_level, (85, 215, 95))
            cv2.polylines(canvas, [zm.polygon_px], True, zcol, 2, cv2.LINE_AA)
            anchor_x = int(np.min(zm.polygon_px[:, 0])) + 6
            anchor_y = int(np.min(zm.polygon_px[:, 1])) + 18
            ztxt = (
                f"{zm.name}: {zm.vehicle_count} veh | Occ {zm.occupancy_pct:.1f}% | "
                f"Q:{zm.queued_count} ({zm.queue_length_m:.1f}m) [{zm.congestion_level}]"
            )
            cv2.putText(canvas, ztxt, (anchor_x, anchor_y), FONT, 0.41, zcol, 1, cv2.LINE_AA)

        # 2. Virtual Counting Lines
        for ls in line_statuses:
            recently_crossed = (now_ts - ls.last_trigger_ts) <= 0.45
            lcol = (80, 255, 120) if recently_crossed else (255, 110, 245)
            thick = 4 if recently_crossed else 2
            cv2.line(canvas, ls.p1_px, ls.p2_px, lcol, thick, cv2.LINE_AA)
            cv2.circle(canvas, ls.p1_px, 4, lcol, -1, cv2.LINE_AA)
            cv2.circle(canvas, ls.p2_px, 4, lcol, -1, cv2.LINE_AA)

            mx = (ls.p1_px[0] + ls.p2_px[0]) // 2
            my = (ls.p1_px[1] + ls.p2_px[1]) // 2
            lbl = f"{ls.name}: {ls.total_count} (+{ls.forward_count}/-{ls.reverse_count})"
            (tw, th), _ = cv2.getTextSize(lbl, FONT, 0.42, 1)
            _draw_panel(canvas, mx - tw // 2 - 5, my - th - 6, mx + tw // 2 + 5, my + 4, alpha=0.82, border_bgr=lcol)
            cv2.putText(canvas, lbl, (mx - tw // 2, my - 1), FONT, 0.42, lcol, 1, cv2.LINE_AA)

        # Pending custom line draw prompt
        if self.line_draw_armed:
            msg = "LINE DRAW MODE: Click 1st endpoint on road" if self._line_first_pt is None else "Click 2nd endpoint to finish counting line"
            _draw_panel(canvas, w // 2 - 190, 48, w // 2 + 190, 76, bg_bgr=(25, 65, 85), alpha=0.9, border_bgr=(80, 220, 255))
            cv2.putText(canvas, msg, (w // 2 - 178, 67), FONT, 0.45, (180, 240, 255), 1, cv2.LINE_AA)
            if self._line_first_pt is not None:
                cv2.circle(canvas, self._line_first_pt, 6, (80, 240, 255), -1, cv2.LINE_AA)

        # 3. Tracked Vehicles, Speeds & Trajectories
        for veh in vehicles:
            vcol = CLASS_COLORS_BGR.get(veh.category, (215, 215, 215))
            if veh.is_queued:
                vcol = (60, 85, 255)  # Highlight queued/stopped vehicles in red-orange
            x1, y1, x2, y2 = [int(round(c)) for c in veh.bbox_xyxy]

            if len(veh.trail) >= 2:
                pts = np.array(veh.trail[-35:], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts], False, vcol, 2, cv2.LINE_AA)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), vcol, 2)
            tag = f"#{veh.track_id} {veh.category.upper()} {veh.speed_kmh:.0f}km/h"
            if veh.is_queued:
                tag += " [Q]"
            (tw, th), _ = cv2.getTextSize(tag, FONT, 0.42, 1)
            ly = max(th + 46, y1 - 4)
            _draw_panel(canvas, x1, ly - th - 5, x1 + tw + 8, ly + 2, alpha=0.80, border_bgr=vcol)
            cv2.putText(canvas, tag, (x1 + 4, ly - 2), FONT, 0.42, vcol, 1, cv2.LINE_AA)

        # 4. Top ArduPilot Telemetry Bar
        self._draw_top_bar(canvas, telemetry, gsd_m_per_px, fps, is_recording)

        # 5. Bottom-Left Traffic Flow & Congestion Summary Panel
        self._draw_analytics_panel(canvas, vehicles, class_counts, turning_counts, overall_congestion, rolling_flow_vpm, sum(l.total_count for l in line_statuses))

        # 6. Bottom-Right ArduPilot Station-Keeping Control Panel
        self._draw_station_panel(canvas, station_ctrl, telemetry)

        # 7. Footer Hotkeys Legend
        _draw_panel(canvas, 0, h - 26, w, h, bg_bgr=(12, 15, 18), alpha=0.85, border_bgr=None)
        legend = "[H] Station Hold  [W/A/S/D] Nudge Anchor  [[/]] Align Road Yaw  [N] Nadir Gimbal  [L+Click] Add Line  [G] Guided  [Space] E-Stop  [Q] Quit"
        cv2.putText(canvas, legend, (10, h - 8), FONT, 0.41, (195, 205, 212), 1, cv2.LINE_AA)

        return canvas

    def _draw_top_bar(
        self,
        canvas: np.ndarray,
        tel: TelemetrySnapshot,
        gsd_m_per_px: float,
        fps: float,
        is_recording: bool,
    ) -> None:
        _, w = canvas.shape[:2]
        _draw_panel(canvas, 0, 0, w, 40, bg_bgr=(14, 18, 22), alpha=0.86, border_bgr=(50, 65, 75))

        lcol = (90, 235, 115) if tel.connected else (70, 75, 240)
        cv2.circle(canvas, (16, 20), 6, lcol, -1, cv2.LINE_AA)
        cv2.putText(canvas, "MAVLINK OK" if tel.connected else "NO MAVLINK", (28, 25), FONT, 0.46, lcol, 1, cv2.LINE_AA)

        mcol = (90, 235, 120) if tel.flight_mode.upper() == "GUIDED" else (80, 200, 245)
        cv2.putText(canvas, f"MODE: {tel.flight_mode}", (142, 25), FONT, 0.48, mcol, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "ARMED" if tel.armed else "DISARMED",
            (298, 25),
            FONT,
            0.46,
            (80, 220, 255) if tel.armed else (160, 165, 170),
            1,
            cv2.LINE_AA,
        )

        pitch_str = f"{tel.gimbal_pitch_deg:.0f}deg" if tel.gimbal_pitch_deg is not None else "CFG"
        nav = (
            f"ALT: {tel.alt_rel_m:5.1f}m   GSD: {gsd_m_per_px*100:4.1f}cm/px   "
            f"HDG: {tel.yaw_deg:05.1f}deg   GIMBAL: {pitch_str}   "
            f"GPS: {tel.lat:.5f}, {tel.lon:.5f}"
        )
        cv2.putText(canvas, nav, (398, 25), FONT, 0.43, (215, 225, 230), 1, cv2.LINE_AA)

        rtxt = f"{fps:4.1f} FPS"
        cv2.putText(canvas, rtxt, (w - 135, 25), FONT, 0.45, (210, 220, 225), 1, cv2.LINE_AA)
        if is_recording:
            cv2.circle(canvas, (w - 50, 20), 5, (50, 50, 245), -1, cv2.LINE_AA)
            cv2.putText(canvas, "REC", (w - 40, 25), FONT, 0.45, (90, 90, 250), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_analytics_panel(
        canvas: np.ndarray,
        vehicles: Sequence[TrackedVehicle],
        class_counts: Dict[str, int],
        turning_counts: Dict[str, int],
        overall_congestion: str,
        rolling_flow_vpm: float,
        total_line_crossings: int,
    ) -> None:
        h, _ = canvas.shape[:2]
        px1, py1, px2, py2 = 12, h - 172, 445, h - 34
        _draw_panel(canvas, px1, py1, px2, py2)

        ccol = CONGESTION_COLORS_BGR.get(overall_congestion, (85, 215, 95))
        cv2.putText(
            canvas,
            f"TRAFFIC ANALYTICS   [{overall_congestion}]",
            (px1 + 10, py1 + 20),
            FONT,
            0.47,
            ccol,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Flow: {rolling_flow_vpm:5.1f} veh/min  |  Line Counts: {total_line_crossings}  |  Active: {len(vehicles)}",
            (px1 + 10, py1 + 44),
            FONT,
            0.43,
            (220, 228, 234),
            1,
            cv2.LINE_AA,
        )

        cls_line = (
            f"Car: {class_counts.get('car', 0)}   Motorcycle: {class_counts.get('motorcycle', 0)}   "
            f"Bus: {class_counts.get('bus', 0)}   Truck: {class_counts.get('truck', 0)}   "
            f"Van/Oth: {class_counts.get('van', 0) + class_counts.get('other_vehicle', 0)}"
        )
        cv2.putText(canvas, cls_line, (px1 + 10, py1 + 68), FONT, 0.42, (165, 225, 245), 1, cv2.LINE_AA)

        turn_line = (
            f"Turns -> Straight: {turning_counts.get('STRAIGHT', 0)}  "
            f"Left: {turning_counts.get('LEFT_TURN', 0)}  "
            f"Right: {turning_counts.get('RIGHT_TURN', 0)}  "
            f"U-Turn: {turning_counts.get('U_TURN', 0)}"
        )
        cv2.putText(canvas, turn_line, (px1 + 10, py1 + 92), FONT, 0.42, (205, 215, 222), 1, cv2.LINE_AA)

        queued_now = sum(1 for v in vehicles if v.is_queued)
        mean_spd = float(np.mean([v.speed_kmh for v in vehicles])) if vehicles else 0.0
        cv2.putText(
            canvas,
            f"Mean Speed: {mean_spd:4.1f} km/h   |   Queued Vehicles Now: {queued_now}",
            (px1 + 10, py1 + 116),
            FONT,
            0.42,
            (190, 235, 190) if queued_now == 0 else (110, 175, 255),
            1,
            cv2.LINE_AA,
        )

    def _draw_station_panel(
        self,
        canvas: np.ndarray,
        ctrl: StationControlDecision,
        tel: TelemetrySnapshot,
    ) -> None:
        h, w = canvas.shape[:2]
        px1, py1, px2, py2 = w - 385, h - 172, w - 12, h - 34
        _draw_panel(canvas, px1, py1, px2, py2)

        bcol = (85, 235, 120) if ctrl.command_active else (145, 180, 205)
        st = "STATION HOLD ACTIVE" if ctrl.command_active else f"INHIBITED ({ctrl.inhibit_reason})"
        cv2.putText(canvas, f"ARDUPILOT: {st}", (px1 + 10, py1 + 20), FONT, 0.44, bcol, 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"Road Azimuth Lock: {ctrl.locked_yaw_deg:05.1f}deg  (UAV: {tel.yaw_deg:05.1f}deg)",
            (px1 + 10, py1 + 45),
            FONT,
            0.42,
            (210, 220, 226),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Anchor Drift: {ctrl.anchor_drift_m:4.1f}m   |   Leash: {ctrl.excursion_from_origin_m:4.1f}/{self.station_cfg.max_excursion_m:.0f}m",
            (px1 + 10, py1 + 69),
            FONT,
            0.42,
            (210, 220, 226),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Cmd Vel: ({ctrl.vx_forward_m_s:+.2f}, {ctrl.vy_right_m_s:+.2f}) m/s  YawRate: {ctrl.yaw_rate_deg_s:+.1f} deg/s",
            (px1 + 10, py1 + 95),
            FONT,
            0.41,
            (170, 230, 195),
            1,
            cv2.LINE_AA,
        )

    def show_and_poll_key(self, annotated_frame: np.ndarray) -> int:
        if not self.enable_window:
            return -1
        self.setup_window()
        cv2.imshow(self.WINDOW_NAME, annotated_frame)
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        if self._window_initialized:
            try:
                cv2.destroyWindow(self.WINDOW_NAME)
            except Exception:
                pass
            self._window_initialized = False
