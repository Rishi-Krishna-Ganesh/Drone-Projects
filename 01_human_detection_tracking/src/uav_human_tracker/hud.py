"""Tactical UAV operator HUD renderer and interactive mouse target selection."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .alerts import AlertEvent
from .ardupilot_mavlink import TelemetrySnapshot
from .config import ControlConfig
from .controller import ControlDecision
from .geo_estimator import GroundEstimate
from .kalman_reid import TrackedPerson

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_panel(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    bg_bgr: Tuple[int, int, int] = (18, 22, 26),
    alpha: float = 0.72,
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


def _draw_corner_reticle(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    bw = max(10, x2 - x1)
    bh = max(10, y2 - y1)
    corner = max(8, min(22, min(bw, bh) // 4))
    # Top-left
    cv2.line(img, (x1, y1), (x1 + corner, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + corner), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - corner, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + corner), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + corner, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - corner), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - corner, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - corner), color, thickness, cv2.LINE_AA)


class OperatorHUD:
    """Renders real-time aerial detections, track trails, telemetry, alerts, and safety gauges."""

    WINDOW_NAME = "UAV Human Detection & ArduPilot Telemetry Control"

    def __init__(self, control_cfg: ControlConfig, enable_window: bool = True) -> None:
        self.ctrl_cfg = control_cfg
        self.enable_window = enable_window
        self._pending_click: Optional[Tuple[int, int]] = None
        self._window_initialized = False

    def setup_window(self) -> None:
        if not self.enable_window or self._window_initialized:
            return
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        self._window_initialized = True

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_click = (int(x), int(y))

    def pop_click(self) -> Optional[Tuple[int, int]]:
        clk = self._pending_click
        self._pending_click = None
        return clk

    def render(
        self,
        frame_bgr: np.ndarray,
        tracks: Sequence[TrackedPerson],
        geo_by_id: Dict[int, GroundEstimate],
        locked_target: Optional[TrackedPerson],
        locked_geo: GroundEstimate,
        telemetry: TelemetrySnapshot,
        control: ControlDecision,
        alerts: Sequence[AlertEvent],
        fps: float,
        is_recording: bool,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        cx_img, cy_img = w // 2, h // 2

        # 1. Center crosshair & visual servoing deadband gate
        db_w = int(self.ctrl_cfg.deadband_x * (0.5 * w))
        db_h = int(self.ctrl_cfg.deadband_y * (0.5 * h))
        cv2.rectangle(
            canvas,
            (cx_img - db_w, cy_img - db_h),
            (cx_img + db_w, cy_img + db_h),
            (95, 110, 95),
            1,
        )
        cv2.line(canvas, (cx_img - 16, cy_img), (cx_img + 16, cy_img), (160, 185, 160), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx_img, cy_img - 16), (cx_img, cy_img + 16), (160, 185, 160), 1, cv2.LINE_AA)

        locked_id = locked_target.track_id if locked_target is not None else None

        # 2. Render non-locked detected humans
        for trk in tracks:
            if trk.track_id == locked_id:
                continue
            self._draw_person_track(canvas, trk, geo_by_id.get(trk.track_id), is_locked=False)

        # 3. Render locked target on top (including coasting state)
        if locked_target is not None:
            self._draw_person_track(canvas, locked_target, locked_geo, is_locked=True)
            tx, ty = int(round(locked_target.center_px[0])), int(round(locked_target.center_px[1]))
            line_col = (0, 190, 255) if not locked_target.is_coasting else (0, 140, 220)
            cv2.line(canvas, (cx_img, cy_img), (tx, ty), line_col, 1, cv2.LINE_AA)

        # 4. Top ArduPilot Telemetry Status Bar
        self._draw_top_telemetry_bar(canvas, telemetry, fps, is_recording)

        # 5. Active Operator Alert Banners
        self._draw_alert_banners(canvas, alerts)

        # 6. Bottom-Left Target & Geo-Observation Panel
        self._draw_target_panel(canvas, tracks, locked_target, locked_geo)

        # 7. Bottom-Right Autopilot Safety & Command Panel
        self._draw_control_panel(canvas, control)

        # 8. Footer Controls Legend
        _draw_panel(canvas, 0, h - 26, w, h, bg_bgr=(12, 15, 18), alpha=0.82, border_bgr=None)
        legend = "[Click] Lock Person  [Tab] Cycle  [U] Unlock  [F] Follow On/Off  [M] Yaw/Pos Mode  [G] Guided  [Space] E-Stop  [R] Rec  [Q] Quit"
        cv2.putText(canvas, legend, (12, h - 8), FONT, 0.43, (195, 205, 212), 1, cv2.LINE_AA)

        return canvas

    def _draw_person_track(
        self,
        canvas: np.ndarray,
        trk: TrackedPerson,
        geo: Optional[GroundEstimate],
        is_locked: bool,
    ) -> None:
        x1, y1, x2, y2 = [int(round(v)) for v in trk.smoothed_bbox_xyxy]
        cx, cy = int(round(trk.center_px[0])), int(round(trk.center_px[1]))
        vx, vy = trk.velocity_px_s

        if is_locked:
            color = (0, 165, 255) if trk.is_coasting else (0, 215, 255)
            # Breadcrumb trail
            if len(trk.trail) >= 2:
                pts = np.array(trk.trail, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts], False, (0, 180, 255), 2, cv2.LINE_AA)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 110, 140), 1)
            _draw_corner_reticle(canvas, x1, y1, x2, y2, color, thickness=3)
            tag = f"LOCKED ID #{trk.track_id}" + (" [COAST]" if trk.is_coasting else f" {trk.confidence:.2f}")
        else:
            color = (210, 225, 65)
            if len(trk.trail) >= 2:
                pts = np.array(trk.trail[-20:], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts], False, (150, 170, 50), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
            tag = f"ID #{trk.track_id} ({trk.confidence:.2f})"

        if geo is not None and geo.valid:
            tag += f" | {geo.slant_range_m:.1f}m"

        # Label pill above bounding box
        (tw, th), _ = cv2.getTextSize(tag, FONT, 0.47, 1)
        ly = max(th + 46, y1 - 6)
        _draw_panel(
            canvas,
            x1,
            ly - th - 6,
            x1 + tw + 10,
            ly + 2,
            bg_bgr=(35, 30, 12) if is_locked else (20, 32, 32),
            alpha=0.82,
            border_bgr=color,
        )
        cv2.putText(canvas, tag, (x1 + 5, ly - 3), FONT, 0.47, color, 1, cv2.LINE_AA)

        # Kalman image-space velocity vector arrow (0.5s lookahead)
        speed_px = float(np.hypot(vx, vy))
        if speed_px > 6.0:
            end_x = int(round(cx + 0.5 * vx))
            end_y = int(round(cy + 0.5 * vy))
            cv2.arrowedLine(canvas, (cx, cy), (end_x, end_y), color, 2, cv2.LINE_AA, tipLength=0.25)

    def _draw_top_telemetry_bar(
        self,
        canvas: np.ndarray,
        tel: TelemetrySnapshot,
        fps: float,
        is_recording: bool,
    ) -> None:
        h, w = canvas.shape[:2]
        _draw_panel(canvas, 0, 0, w, 40, bg_bgr=(14, 18, 22), alpha=0.84, border_bgr=(50, 65, 75))

        link_col = (90, 230, 110) if tel.connected else (70, 75, 240)
        link_txt = "MAVLINK OK" if tel.connected else "NO MAVLINK"
        cv2.circle(canvas, (18, 20), 6, link_col, -1, cv2.LINE_AA)
        cv2.putText(canvas, link_txt, (30, 25), FONT, 0.48, link_col, 1, cv2.LINE_AA)

        mode_col = (
            (90, 235, 120)
            if tel.flight_mode.upper() == "GUIDED"
            else ((80, 200, 245) if tel.connected else (140, 140, 140))
        )
        arm_txt = "ARMED" if tel.armed else "DISARMED"
        arm_col = (80, 220, 255) if tel.armed else (160, 165, 170)

        cv2.putText(canvas, f"MODE: {tel.flight_mode}", (150, 25), FONT, 0.50, mode_col, 2, cv2.LINE_AA)
        cv2.putText(canvas, arm_txt, (315, 25), FONT, 0.48, arm_col, 1, cv2.LINE_AA)

        nav_txt = (
            f"ALT: {tel.alt_rel_m:5.1f}m   HDG: {tel.yaw_deg:05.1f}deg   "
            f"GPS: Fix{tel.gps_fix_type}/{tel.satellites_visible}sat   "
            f"POS: {tel.lat:.5f}, {tel.lon:.5f}"
        )
        cv2.putText(canvas, nav_txt, (425, 25), FONT, 0.45, (215, 225, 230), 1, cv2.LINE_AA)

        batt_str = f"{tel.battery_voltage_v:.1f}V"
        if tel.battery_remaining_pct >= 0:
            batt_str += f" ({tel.battery_remaining_pct}%)"
        right_txt = f"BAT: {batt_str}  |  {fps:4.1f} FPS"
        (rw, _), _ = cv2.getTextSize(right_txt, FONT, 0.45, 1)
        rx = max(920, w - rw - 75)
        cv2.putText(canvas, right_txt, (rx, 25), FONT, 0.45, (210, 220, 225), 1, cv2.LINE_AA)

        if is_recording:
            cv2.circle(canvas, (w - 48, 20), 5, (50, 50, 245), -1, cv2.LINE_AA)
            cv2.putText(canvas, "REC", (w - 38, 25), FONT, 0.45, (90, 90, 250), 1, cv2.LINE_AA)

    def _draw_alert_banners(self, canvas: np.ndarray, alerts: Sequence[AlertEvent]) -> None:
        if not alerts:
            return
        h, w = canvas.shape[:2]
        y = 50
        for evt in alerts:
            if evt.level == "CRITICAL":
                bg, border, fg = (25, 25, 95), (60, 70, 250), (190, 195, 255)
            elif evt.level == "WARNING":
                bg, border, fg = (20, 55, 85), (40, 175, 245), (180, 230, 255)
            else:
                bg, border, fg = (22, 55, 35), (80, 200, 120), (200, 245, 215)

            txt = f"[{evt.level}] {evt.message}"
            (tw, th), _ = cv2.getTextSize(txt, FONT, 0.48, 1)
            bx1 = max(10, (w - tw) // 2 - 14)
            bx2 = min(w - 10, (w + tw) // 2 + 14)
            _draw_panel(canvas, bx1, y, bx2, y + th + 12, bg_bgr=bg, alpha=0.86, border_bgr=border)
            cv2.putText(canvas, txt, (bx1 + 12, y + th + 4), FONT, 0.48, fg, 1, cv2.LINE_AA)
            y += th + 18

    def _draw_target_panel(
        self,
        canvas: np.ndarray,
        tracks: Sequence[TrackedPerson],
        locked: Optional[TrackedPerson],
        geo: GroundEstimate,
    ) -> None:
        h, _ = canvas.shape[:2]
        px1, py1, px2, py2 = 12, h - 168, 395, h - 34
        _draw_panel(canvas, px1, py1, px2, py2)

        cv2.putText(
            canvas,
            f"TARGET TRACKING  (Persons in view: {len(tracks)})",
            (px1 + 10, py1 + 20),
            FONT,
            0.47,
            (110, 220, 245),
            1,
            cv2.LINE_AA,
        )

        if locked is None:
            cv2.putText(
                canvas,
                "Locked Target: NONE (Click person or press Tab)",
                (px1 + 10, py1 + 48),
                FONT,
                0.44,
                (170, 180, 185),
                1,
                cv2.LINE_AA,
            )
            return

        status = "COASTING (OCCLUDED)" if locked.is_coasting else "TRACKING LOCKED"
        st_col = (0, 170, 255) if locked.is_coasting else (0, 225, 255)
        cv2.putText(
            canvas,
            f"Target ID #{locked.track_id}  [{status}]",
            (px1 + 10, py1 + 44),
            FONT,
            0.46,
            st_col,
            1,
            cv2.LINE_AA,
        )
        ex, ey = locked.norm_error_xy
        vx, vy = locked.velocity_px_s
        cv2.putText(
            canvas,
            f"Img Err: ({ex:+.2f}, {ey:+.2f})  Vel: ({vx:+.0f}, {vy:+.0f}) px/s",
            (px1 + 10, py1 + 66),
            FONT,
            0.43,
            (215, 225, 230),
            1,
            cv2.LINE_AA,
        )

        if geo.valid:
            cv2.putText(
                canvas,
                f"Ground: {geo.horizontal_distance_m:.1f}m horiz | {geo.slant_range_m:.1f}m slant | Brg {geo.bearing_deg:.0f}deg",
                (px1 + 10, py1 + 88),
                FONT,
                0.43,
                (215, 225, 230),
                1,
                cv2.LINE_AA,
            )
            if geo.target_lat is not None and geo.target_lon is not None:
                cv2.putText(
                    canvas,
                    f"Est GPS: {geo.target_lat:.6f}, {geo.target_lon:.6f}",
                    (px1 + 10, py1 + 110),
                    FONT,
                    0.43,
                    (150, 235, 175),
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                canvas,
                "Ground Projection: awaiting altitude / ray below horizon",
                (px1 + 10, py1 + 88),
                FONT,
                0.42,
                (150, 160, 168),
                1,
                cv2.LINE_AA,
            )

    def _draw_control_panel(self, canvas: np.ndarray, ctrl: ControlDecision) -> None:
        h, w = canvas.shape[:2]
        px1, py1, px2, py2 = w - 375, h - 168, w - 12, h - 34
        _draw_panel(canvas, px1, py1, px2, py2)

        badge_col = (85, 235, 120) if ctrl.command_active else (140, 175, 200)
        state_str = "FOLLOW ACTIVE" if ctrl.command_active else f"INHIBITED ({ctrl.inhibit_reason})"
        cv2.putText(canvas, f"AUTOPILOT: {state_str}", (px1 + 10, py1 + 20), FONT, 0.45, badge_col, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Control Mode: {ctrl.control_mode.upper()}   Leash: {ctrl.excursion_from_engage_m:.1f}/{self.ctrl_cfg.max_excursion_m:.0f}m",
            (px1 + 10, py1 + 44),
            FONT,
            0.42,
            (205, 215, 222),
            1,
            cv2.LINE_AA,
        )

        # Bounded Command Gauges
        self._draw_sym_gauge(
            canvas,
            px1 + 10,
            py1 + 64,
            340,
            f"Yaw Rate: {ctrl.yaw_rate_deg_s:+5.1f} / {self.ctrl_cfg.max_yaw_rate_deg_s:.0f} deg/s",
            ctrl.yaw_rate_deg_s / max(1e-3, self.ctrl_cfg.max_yaw_rate_deg_s),
        )
        self._draw_sym_gauge(
            canvas,
            px1 + 10,
            py1 + 96,
            340,
            f"Fwd Vel : {ctrl.vx_forward_m_s:+5.2f} / {self.ctrl_cfg.max_forward_speed_m_s:.1f} m/s",
            ctrl.vx_forward_m_s / max(1e-3, self.ctrl_cfg.max_forward_speed_m_s),
        )

    @staticmethod
    def _draw_sym_gauge(
        canvas: np.ndarray,
        x: int,
        y: int,
        width: int,
        label: str,
        ratio: float,
    ) -> None:
        cv2.putText(canvas, label, (x, y), FONT, 0.41, (215, 225, 230), 1, cv2.LINE_AA)
        bar_y1, bar_y2 = y + 5, y + 14
        cv2.rectangle(canvas, (x, bar_y1), (x + width, bar_y2), (45, 55, 62), -1)
        mid = x + width // 2
        r = max(-1.0, min(1.0, float(ratio)))
        fill_x = int(round(mid + r * (width // 2)))
        col = (80, 220, 120) if abs(r) < 0.85 else (50, 180, 255)
        cv2.rectangle(canvas, (min(mid, fill_x), bar_y1), (max(mid, fill_x), bar_y2), col, -1)
        cv2.line(canvas, (mid, bar_y1 - 1), (mid, bar_y2 + 1), (200, 210, 215), 1)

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
