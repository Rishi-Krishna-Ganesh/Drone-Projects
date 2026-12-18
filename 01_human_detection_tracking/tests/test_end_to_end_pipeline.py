"""End-to-end pipeline verification: real YOLO11n + BoT-SORT, HUD rendering, bounded commands, and deliverables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from uav_human_tracker.cli import main as cli_main


def test_end_to_end_cli_synthetic_mission_deliverables(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    rc = cli_main(
        [
            "--source",
            "synthetic",
            "--mock-telemetry",
            "--auto-lock-first",
            "--engage-follow",
            "--control-mode",
            "yaw_and_position",
            "--headless",
            "--max-frames",
            "18",
            "--output-dir",
            str(out_dir),
            "--session-name",
            "e2e_verify",
        ]
    )
    assert rc == 0

    session_dir = out_dir / "e2e_verify"
    assert session_dir.exists()

    # 1. Annotated video deliverable
    videos = list(session_dir.glob("annotated_recording.*"))
    assert len(videos) == 1
    assert videos[0].stat().st_size > 10_000

    # 2. GPS-tagged observation CSV deliverable
    csv_path = session_dir / "gps_observations.csv"
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 10
    locked_rows = [r for r in rows if r["is_locked_target"] == "1"]
    assert len(locked_rows) >= 5
    # Verify GPS projection & bounded command columns populated
    sample = locked_rows[-1]
    assert sample["geo_valid"] == "1"
    assert float(sample["est_target_lat"]) != 0.0
    assert float(sample["est_target_lon"]) != 0.0
    assert abs(float(sample["cmd_yaw_rate_deg_s"])) <= 20.001
    assert abs(float(sample["cmd_vx_m_s"])) <= 1.501

    # 3. Track history JSON deliverable
    tracks_json = session_dir / "track_history.json"
    assert tracks_json.exists()
    payload = json.loads(tracks_json.read_text(encoding="utf-8"))
    assert payload["total_unique_tracks"] >= 1
    assert any(t["was_locked_target"] for t in payload["tracks"])
    assert any(len(t["gps_observations"]) > 0 for t in payload["tracks"])

    # 4. Alerts JSONL deliverable
    alerts_jsonl = session_dir / "alerts.jsonl"
    assert alerts_jsonl.exists()
    alert_lines = [json.loads(line) for line in alerts_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    codes = {a["code"] for a in alert_lines}
    assert "TARGET_LOCKED" in codes


def test_end_to_end_deepsort_kalman_backend(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs_ds"
    rc = cli_main(
        [
            "--source",
            "synthetic",
            "--tracker",
            "deepsort_kalman",
            "--mock-telemetry",
            "--auto-lock-first",
            "--control-mode",
            "yaw_only",
            "--headless",
            "--no-record",
            "--max-frames",
            "12",
            "--output-dir",
            str(out_dir),
            "--session-name",
            "e2e_deepsort",
        ]
    )
    assert rc == 0
    tracks_json = out_dir / "e2e_deepsort" / "track_history.json"
    payload = json.loads(tracks_json.read_text(encoding="utf-8"))
    assert payload["total_unique_tracks"] >= 2
