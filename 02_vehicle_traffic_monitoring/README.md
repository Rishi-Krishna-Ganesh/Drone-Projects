# Aerial Vehicle Detection, Traffic Monitoring & ArduPilot Telemetry Control

Ground-station / companion-computer software stack for an **ArduPilot Copter** UAV monitoring a road segment or intersection:
1. **Captures stable near-nadir video** from USB/CSI receivers, RTSP/UDP IP gimbal cameras, recorded footage, or a built-in 4-way synthetic intersection simulator.
2. **Detects & classifies multi-class vehicles** (`car`, `motorcycle`, `bus`, `truck`, `van`, `other_vehicle`) across both **COCO** (`yolo11n.pt`) and **VisDrone** aerial checkpoints.
3. **Tracks vehicles without duplicate counts** using **ByteTrack** or **BoT-SORT** (`sparseOptFlow` ego-motion compensation), converting pixel speeds into physical **`km/h`** via ArduPilot telemetry altitude and camera FOV Ground Sample Distance (GSD).
4. **Runs road & intersection analytics**:
   - **Directed Virtual Counting Lines** (forward/reverse flow counts by vehicle class, plus interactive HUD line drawing).
   - **Polygonal Road Regions** measuring spatial occupancy (`%`), physical vehicle density (`veh / 1000 m²`), stopped/slow **queue count & physical queue length (`m`)**, and live **congestion level** (`FREE_FLOW`, `MODERATE`, `HEAVY`, `GRIDLOCK`).
   - **Turning Movement Classification** (`STRAIGHT`, `LEFT_TURN`, `RIGHT_TURN`, `U_TURN`) and **Hierarchical Trajectory Clustering** of dominant traffic corridors.
5. **Controls the ArduPilot UAV via MAVLink Telemetry**:
   - Safety-bounded **`STATION_HOLD`** locks the UAV over the intersection GPS anchor and road azimuth (`locked_yaw_deg`) so counting lines and polygons remain registered on the lanes, supports `W/A/S/D` & `[`/`]` bounded framing nudges, and commands near-nadir gimbal pitch (`MAV_CMD_DO_MOUNT_CONTROL`).
6. **Exports complete deliverables**: annotated `.mp4` footage, `traffic_timeseries_charts.png`, interactive `traffic_dashboard.html`, **QGIS-ready `traffic_geodata.geojson`**, `line_crossings.csv`, `timeseries_flow_congestion.csv`, and `traffic_report.json`.

---

## Quick Start

```powershell
cd "d:\Projects\Drone v2\02_vehicle_traffic_monitoring"
.\.venv\Scripts\Activate.ps1

# 1. Hardware-free 4-way intersection demo (generates video, charts, HTML dashboard & QGIS GeoJSON)
python main.py --source synthetic --mock-telemetry --max-frames 180

# 2. Live ArduPilot drone over SiK Telemetry Radio (COM5 @ 57600) + RTSP nadir gimbal camera
python main.py --mavlink COM5 --baud 57600 --source "rtsp://192.168.144.25:8554/main.264" --gimbal-pitch -88

# 3. Live drone via Mission Planner / MAVProxy UDP forward + VisDrone fine-tuned weights
python main.py --mavlink udp:127.0.0.1:14550 --source 0 --model runs/detect/visdrone_vehicles/weights/best.pt --imgsz 960
```

---

## Operator HUD Hotkeys

| Input | Action |
| :--- | :--- |
| **`H`** | Arm / Disarm ArduPilot **`STATION_HOLD`** (locks GPS observation anchor & road heading) |
| **`W` / `S` / `A` / `D`** | Nudge intersection observation GPS anchor Forward / Back / Left / Right (`1.5 m` bounded steps) |
| **`[` / `]`** | Rotate locked road-alignment heading (`-5°` / `+5°`) |
| **`N`** | Command MAVLink camera gimbal to near-nadir pitch (`-88°`) |
| **`L` + 2 Left-Clicks** | Draw a new live virtual counting line directly on the road view |
| **`G`** | Request ArduPilot `GUIDED` flight mode |
| **`Spacebar`** | **Emergency Hold** — disarms `STATION_HOLD` and transmits `(0, 0, 0)` hover |
| **`R`** | Pause / resume annotated MP4 recording |
| **`Q` / `ESC`** | Clean exit — sends hover-stop and generates all charts, HTML dashboard, CSVs & QGIS GeoJSON |

---

## Deliverables Generated per Session (`outputs/traffic_YYYYMMDD_HHMMSS/`)

- `annotated_traffic.mp4` — Annotated aerial footage with class-colored boxes, `km/h` speeds, trails, flashing counting gates, congestion-shaded road polygons, and ArduPilot telemetry HUD.
- `traffic_timeseries_charts.png` — 4-panel Matplotlib analytics chart (Flow & Speed timeline, Counts by Class, Occupancy & Queue Length timeline, Clustered Movement Corridors).
- `traffic_dashboard.html` — Self-contained dark-mode executive HTML dashboard embedding KPIs, tables, and charts.
- `traffic_geodata.geojson` — WGS84 GeoJSON `FeatureCollection` (Counting Lines, Road Zones, and GPS-tagged Vehicle Crossings) ready to open directly in **QGIS**.
- `line_crossings.csv`, `timeseries_flow_congestion.csv`, and `traffic_report.json`.
