"""Live Web Ground Control Station (GCS) server: MJPEG webcam/UAV stream, telemetry & ArduPilot controls."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>UAV Live Web GCS</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
  header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 10px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .brand { font-weight: 700; font-size: 1.05rem; letter-spacing: 0.4px; color: var(--accent); }
  .pill { padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; background: #1e293b; }
  .ok { color: var(--green); border: 1px solid rgba(34,197,94,0.4); }
  .bad { color: var(--red); border: 1px solid rgba(239,68,68,0.4); }
  .layout { display: grid; grid-template-columns: 1fr 360px; gap: 14px; padding: 14px; height: calc(100vh - 50px); }
  @media (max-width: 980px) { .layout { grid-template-columns: 1fr; height: auto; } }
  .video-box {
    background: #000; border: 1px solid var(--border); border-radius: 10px;
    display: flex; align-items: center; justify-content: center; overflow: hidden; position: relative;
  }
  .video-box img { width: 100%; height: 100%; object-fit: contain; }
  .sidebar { display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .card h3 { margin: 0 0 10px 0; font-size: 0.88rem; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .tel-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.86rem; }
  .tel-item { background: #0f172a; padding: 7px 9px; border-radius: 6px; border: 1px solid #1e293b; }
  .tel-lbl { font-size: 0.72rem; color: var(--muted); }
  .tel-val { font-weight: 600; font-size: 0.95rem; margin-top: 2px; }
  .btn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .dpad { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 8px; }
  button {
    cursor: pointer; border: 1px solid #334155; background: #1e293b; color: var(--text);
    padding: 9px 10px; border-radius: 7px; font-weight: 600; font-size: 0.83rem; transition: 0.12s;
  }
  button:hover { background: #334155; }
  button.primary { background: #0284c7; border-color: #0369a1; }
  button.primary:hover { background: #0369a1; }
  button.active { background: #16a34a; border-color: #15803d; }
  button.danger { background: #dc2626; border-color: #b91c1c; width: 100%; padding: 11px; font-size: 0.92rem; }
  button.danger:hover { background: #b91c1c; }
  .status-line { font-size: 0.8rem; color: var(--amber); margin-top: 8px; min-height: 18px; }
</style>
</head>
<body>
<header>
  <div class="brand">UAV LIVE WEB GCS &mdash; ArduPilot Telemetry &amp; Vision</div>
  <div style="display:flex; gap:10px; align-items:center;">
    <span id="mav-pill" class="pill bad">MAVLINK: ---</span>
    <span id="mode-pill" class="pill">MODE: ---</span>
    <span id="arm-pill" class="pill">---</span>
  </div>
</header>

<div class="layout">
  <div class="video-box">
    <img src="/video_feed" alt="Live UAV / Webcam Feed"/>
  </div>

  <div class="sidebar">
    <div class="card">
      <h3>ArduPilot Telemetry</h3>
      <div class="tel-grid">
        <div class="tel-item"><div class="tel-lbl">Altitude (AGL)</div><div class="tel-val" id="t-alt">-- m</div></div>
        <div class="tel-item"><div class="tel-lbl">Heading (Yaw)</div><div class="tel-val" id="t-yaw">-- deg</div></div>
        <div class="tel-item"><div class="tel-lbl">GPS Fix / Sats</div><div class="tel-val" id="t-gps">--</div></div>
        <div class="tel-item"><div class="tel-lbl">Battery</div><div class="tel-val" id="t-bat">-- V</div></div>
        <div class="tel-item" style="grid-column: span 2;"><div class="tel-lbl">Position (Lat, Lon)</div><div class="tel-val" id="t-pos">--</div></div>
      </div>
    </div>

    <div class="card">
      <h3>Traffic &amp; Detection</h3>
      <div class="tel-grid">
        <div class="tel-item"><div class="tel-lbl">Active Vehicles</div><div class="tel-val" id="a-veh">0</div></div>
        <div class="tel-item"><div class="tel-lbl">Line Crossings</div><div class="tel-val" id="a-cnt">0</div></div>
        <div class="tel-item"><div class="tel-lbl">Flow Rate</div><div class="tel-val" id="a-flow">0.0 /min</div></div>
        <div class="tel-item"><div class="tel-lbl">Congestion</div><div class="tel-val" id="a-cong">FREE_FLOW</div></div>
      </div>
    </div>

    <div class="card">
      <h3>GCS Flight &amp; Station Control</h3>
      <div class="btn-grid">
        <button id="btn-hold" class="primary" onclick="sendCmd('toggle_hold')">Station Hold: OFF</button>
        <button onclick="sendCmd('mode_guided')">Set GUIDED</button>
        <button onclick="sendCmd('mode_loiter')">Set LOITER</button>
        <button onclick="sendCmd('mode_rtl')">Set RTL</button>
        <button onclick="sendCmd('nadir_gimbal')">Nadir Gimbal (-88&deg;)</button>
        <button onclick="sendCmd('toggle_record')">Toggle Record</button>
      </div>

      <div class="dpad">
        <button onclick="sendCmd('yaw_left')">&#8634; Yaw -5&deg;</button>
        <button onclick="sendCmd('nudge_fwd')">&#9650; Fwd</button>
        <button onclick="sendCmd('yaw_right')">Yaw +5&deg; &#8635;</button>
        <button onclick="sendCmd('nudge_left')">&#9664; Left</button>
        <button onclick="sendCmd('nudge_back')">&#9660; Back</button>
        <button onclick="sendCmd('nudge_right')">Right &#9654;</button>
      </div>

      <div style="margin-top:10px;">
        <button class="danger" onclick="sendCmd('estop')">EMERGENCY HOVER STOP</button>
      </div>
      <div class="status-line" id="cmd-status"></div>
    </div>
  </div>
</div>

<script>
async function sendCmd(action) {
  try {
    const r = await fetch('/api/command', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action})
    });
    const d = await r.json();
    document.getElementById('cmd-status').textContent = d.message || action;
  } catch (e) {
    document.getElementById('cmd-status').textContent = 'Command error: ' + e;
  }
}

async function pollState() {
  try {
    const r = await fetch('/api/state');
    const s = await r.json();

    const mavPill = document.getElementById('mav-pill');
    mavPill.textContent = s.connected ? 'MAVLINK: OK' : 'MAVLINK: LOST';
    mavPill.className = 'pill ' + (s.connected ? 'ok' : 'bad');

    document.getElementById('mode-pill').textContent = 'MODE: ' + s.flight_mode;
    document.getElementById('arm-pill').textContent = s.armed ? 'ARMED' : 'DISARMED';

    document.getElementById('t-alt').textContent = s.alt_rel_m.toFixed(1) + ' m';
    document.getElementById('t-yaw').textContent = s.yaw_deg.toFixed(1) + ' deg';
    document.getElementById('t-gps').textContent = 'Fix' + s.gps_fix_type + ' / ' + s.satellites_visible + ' sat';
    document.getElementById('t-bat').textContent = s.battery_voltage_v.toFixed(1) + ' V';
    document.getElementById('t-pos').textContent = s.lat.toFixed(6) + ', ' + s.lon.toFixed(6);

    document.getElementById('a-veh').textContent = s.active_vehicles;
    document.getElementById('a-cnt').textContent = s.total_crossings;
    document.getElementById('a-flow').textContent = s.rolling_flow_vpm.toFixed(1) + ' /min';
    document.getElementById('a-cong').textContent = s.overall_congestion;

    const holdBtn = document.getElementById('btn-hold');
    holdBtn.textContent = s.station_hold_enabled ? 'Station Hold: ON' : 'Station Hold: OFF';
    holdBtn.className = s.station_hold_enabled ? 'active' : 'primary';
  } catch (e) {}
}
setInterval(pollState, 350);
pollState();
</script>
</body>
</html>
"""


class WebGCSServer:
    """Lightweight threaded HTTP + MJPEG server for live webcam/drone view and ArduPilot GCS controls."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8080,
        command_handler: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self._command_handler = command_handler
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_state: Dict[str, Any] = {
            "connected": False,
            "flight_mode": "UNKNOWN",
            "armed": False,
            "alt_rel_m": 0.0,
            "yaw_deg": 0.0,
            "gps_fix_type": 0,
            "satellites_visible": 0,
            "battery_voltage_v": 0.0,
            "lat": 0.0,
            "lon": 0.0,
            "active_vehicles": 0,
            "total_crossings": 0,
            "rolling_flow_vpm": 0.0,
            "overall_congestion": "FREE_FLOW",
            "station_hold_enabled": False,
        }
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/" or self.path == "/index.html":
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/api/state":
                    with parent._lock:
                        body = json.dumps(parent._latest_state).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/video_feed":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        while True:
                            with parent._lock:
                                jpg = parent._latest_jpeg
                            if jpg is not None:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                            time.sleep(0.033)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                if self.path != "/api/command":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                    action = str(data.get("action", ""))
                except Exception:
                    action = ""

                msg = "No handler"
                if parent._command_handler is not None and action:
                    msg = parent._command_handler(action)

                body = json.dumps({"ok": True, "action": action, "message": msg}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, name="web-gcs", daemon=True)
        self._thread.start()
        logger.info("Live Web GCS Dashboard running at %s", self.url)

    def update(self, frame_bgr: np.ndarray, state: Dict[str, Any]) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        with self._lock:
            if ok:
                self._latest_jpeg = buf.tobytes()
            self._latest_state = state

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
