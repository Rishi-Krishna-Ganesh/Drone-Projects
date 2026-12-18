"""End-to-end verification of YOLO11n + ByteTrack intersection analytics, charts, HTML dashboard & QGIS GeoJSON."""

from __future__ import annotations

import json
from pathlib import Path

from uav_traffic_monitor.cli import main as cli_main


def test_end_to_end_traffic_monitoring_deliverables(tmp_path: Path) -> None:
    out_dir = tmp_path / "traffic_out"
    rc = cli_main(
        [
            "--source",
            "synthetic",
            "--mock-telemetry",
            "--engage-station-hold",
            "--headless",
            "--max-frames",
            "75",
            "--output-dir",
            str(out_dir),
            "--session-name",
            "e2e_intersection",
        ]
    )
    assert rc == 0

    sdir = out_dir / "e2e_intersection"
    assert sdir.exists()

    # 1. Annotated video footage
    vids = list(sdir.glob("annotated_traffic.*"))
    assert len(vids) == 1 and vids[0].stat().st_size > 15_000

    # 2. Time-series Matplotlib PNG chart
    chart_png = sdir / "traffic_timeseries_charts.png"
    assert chart_png.exists() and chart_png.stat().st_size > 20_000

    # 3. Interactive HTML Dashboard
    dash_html = sdir / "traffic_dashboard.html"
    assert dash_html.exists()
    html_txt = dash_html.read_text(encoding="utf-8")
    assert "UAV Aerial Vehicle Detection" in html_txt
    assert "data:image/png;base64," in html_txt

    # 4. JSON Traffic Report with multi-class counts & line crossings
    report_json = sdir / "traffic_report.json"
    assert report_json.exists()
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["summary_kpis"]["total_unique_vehicles_detected"] >= 3
    assert rep["summary_kpis"]["total_line_crossing_events"] >= 2

    # 5. QGIS-ready WGS84 GeoJSON FeatureCollection
    geojson_path = sdir / "traffic_geodata.geojson"
    assert geojson_path.exists()
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    kinds = {f["properties"]["feature_kind"] for f in gj["features"]}
    assert "counting_line" in kinds
    assert "road_zone" in kinds
    assert "vehicle_crossing" in kinds
