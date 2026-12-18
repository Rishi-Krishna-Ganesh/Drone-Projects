# AI-Based UAV Human Detection, Tracking & ArduPilot Telemetry Control

Ground-station / companion-computer software stack for an **ArduPilot Copter** UAV that:
1. **Captures live aerial video** from a USB/CSI camera, RTSP/UDP gimbal stream (e.g., SIYI, Herelink, GStreamer), or recorded mission video.
2. **Detects & tracks humans across frames** using **Ultralytics YOLO** (`yolo11n.pt` / VisDrone aerial weights) combined with **BoT-SORT** (sparse optical flow Global Motion Compensation) or **DeepSORT-style Kalman + Appearance Re-ID** association.
3. **Estimates 2D image motion & 3D ground GPS coordinates** via an 8-state constant-velocity Kalman filter and pinhole camera FRD-to-NED ray projection fused with live ArduPilot telemetry (`GLOBAL_POSITION_INT`, `ATTITUDE`, `MOUNT_STATUS`).
4. **Displays a tactical operator HUD** with click-to-lock target selection, motion vectors, track trails, live telemetry, and structured operator alerts.
5. **Transmits strictly safety-bounded observation commands** over MAVLink telemetry (`SET_POSITION_TARGET_LOCAL_NED` in `GUIDED` mode) to keep the locked person in view.
6. **Logs all expected deliverables** per session: annotated `.mp4` recording, GPS-tagged observation `.csv`, track history `.json`, and operator alerts `.jsonl`.

---

## Folder Layout

```text
01_human_detection_tracking/
├── configs/
│   ├── default.yaml             # Main video, YOLO, camera geometry, MAVLink & safety config
│   └── botsort_aerial.yaml      # BoT-SORT config with sparseOptFlow UAV motion compensation
├── scripts/
│   └── train_visdrone_person.py # Optional VisDrone aerial pedestrian fine-tuning script
├── src/uav_human_tracker/
│   ├── ardupilot_mavlink.py     # Async MAVLink telemetry RX & GUIDED body-vel/yaw-rate TX
│   ├── config.py                # Typed config loader & hard safety validator
│   ├── video_capture.py         # Low-latency camera/RTSP/UDP/file/synthetic video ingestion
│   ├── kalman_reid.py           # 2D Kalman motion filter, spatial-HSV Re-ID & DeepSORT tracker
│   ├── detector_tracker.py      # YOLO human detector + BoT-SORT / DeepSORT + Re-ID recovery
│   ├── geo_estimator.py         # Camera geometry + UAV attitude/altitude -> Target GPS projection
│   ├── controller.py            # Target lock manager, PD servoing & multi-layer safety supervisor
│   ├── alerts.py                # Operator alert engine & HUD banner queue
│   ├── hud.py                   # Interactive OpenCV operator HUD & mouse click-to-lock
│   ├── logger.py                # Annotated MP4, GPS-tagged CSV, track history JSON & alerts JSONL
│   ├── pipeline.py              # End-to-end runtime loop with safe hover-stop shutdown
│   └── cli.py                   # CLI parser & overrides
├── tests/                       # Automated unit & integration verification suite
├── main.py                      # Direct launcher (`python main.py ...`)
├── pyproject.toml
└── requirements.txt
```

---

## Quick Start

Activate the project's virtual environment:

```powershell
cd "d:\Projects\Drone v2\01_human_detection_tracking"
.\.venv\Scripts\Activate.ps1
```

### 1. Hardware-Free Bench Test (Synthetic Aerial Video + Mock ArduPilot Telemetry)
Verify the HUD, target locking, geo-projection, bounded yaw/velocity gauges, and mission logging before connecting the radio:

```powershell
python main.py --source synthetic --mock-telemetry --auto-lock-first
```

### 2. Connect to Real ArduPilot Drone via SiK Telemetry Radio (Windows `COMx` or Linux `/dev/ttyUSB0`)
Ensure your ArduPilot Pixhawk telemetry port is configured with `SERIALx_PROTOCOL = 2` (MAVLink2) and matching baud (`SERIALx_BAUD = 57` for 57600):

```powershell
# Windows telemetry radio on COM5 + USB/capture-card receiver (camera 0)
python main.py --mavlink COM5 --baud 57600 --source 0 --control-mode yaw_only

# IP Gimbal RTSP stream (e.g. SIYI A8/ZR10) + SiK radio on COM5
python main.py --mavlink COM5 --baud 57600 --source "rtsp://192.168.144.25:8554/main.264" --gimbal-pitch -35
```

> **Sharing Telemetry with Mission Planner / QGroundControl:**  
> If Mission Planner or QGC already holds the `COM` port, enable UDP MAVLink forwarding in Mission Planner (`Ctrl+F -> Mavlink -> UDP Host 14550`) and connect this software to `--mavlink udp:127.0.0.1:14550`. Because this controller uses `source_system: 245` (`MAV_COMP_ID_ONBOARD_COMPUTER`), it coexists cleanly with your GCS.

### 3. Connect to ArduPilot SITL
```powershell
python main.py --mavlink udp:127.0.0.1:14550 --source path/to/aerial_test.mp4
```

---

## Operator HUD Controls

| Input | Action |
| :--- | :--- |
| **Left-Click on Person** | Lock / switch tracking onto the clicked person ID |
| **`Tab` / `N`** | Cycle target lock across currently detected people |
| **`U`** | Unlock current target |
| **`F`** | **Arm / Disarm `FOLLOW` control** (starts in safe `OBSERVE_ONLY` mode) |
| **`M`** | Toggle between `YAW_ONLY` (heading rotation only) and `YAW_AND_POSITION` (standoff follow) |
| **`G`** | Send MAVLink request to switch ArduPilot into `GUIDED` mode |
| **`Spacebar`** | **Emergency Hold** — immediately disarms `FOLLOW` and commands `(0, 0, 0)` hover |
| **`R`** | Pause / resume annotated MP4 recording |
| **`Q` / `ESC`** | Clean exit (automatically sends hover-stop and flushes all CSV/JSON/MP4 logs) |

---

## Built-In ArduPilot Safety Interlocks

1. **Observe-Only Startup**: No motion commands are ever sent until the operator explicitly toggles `FOLLOW` (`F`).
2. **`GUIDED` + `ARMED` Interlock & RC Pilot Override**: Commands only transmit while ArduPilot reports `ARMED` and `GUIDED`. If the safety pilot flips the RC mode switch to `LOITER`, `POSHOLD`, `RTL`, or `LAND`, `FOLLOW` automatically disengages.
3. **ArduPilot 3-Second Velocity Watchdog**: Commands use `SET_POSITION_TARGET_LOCAL_NED` (`MAV_FRAME_BODY_NED`, velocity + yaw-rate); if the telemetry radio link drops, ArduPilot's native 3-second guided velocity timeout automatically brakes the copter to a stationary hover.
4. **Hard Rate, Speed & Slew Clamps**: Defaults cap yaw rate to `±20 deg/s`, forward velocity to `±1.5 m/s`, lateral velocity to `±1.0 m/s`, and acceleration to `1.0 m/s²`, with a center deadband to prevent hunting.
5. **Altitude Gate & Excursion Geofence Leash**: Control automatically inhibits and commands hover if relative altitude leaves `[2.5m, 80.0m]` or horizontal drift from the `FOLLOW` engagement coordinate exceeds `50m`.
6. **Occlusion Coasting Hold**: If the locked target is momentarily occluded, Kalman prediction tracks its expected position and appearance Re-ID attempts recovery, while the UAV holds zero velocity rather than chasing a blind extrapolation.

---

## Deliverables Generated per Session (`outputs/mission_YYYYMMDD_HHMMSS/`)

- `annotated_recording.mp4` — Full HUD-annotated video with bounding boxes, track IDs, trails, telemetry, and alerts.
- `gps_observations.csv` — Frame-by-frame timestamped observations pairing image bboxes/velocities, UAV telemetry, projected target GPS coordinates, and autopilot commands.
- `track_history.json` — Per-ID lifecycle summary with image trajectories and GPS observation tracks.
- `alerts.jsonl` — Structured log of all operator and safety alerts.
