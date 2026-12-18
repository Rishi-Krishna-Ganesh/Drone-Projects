"""Deliverables exporter: annotated MP4, CSV logs, JSON report, Matplotlib time-series charts, HTML dashboard & QGIS GeoJSON."""

from __future__ import annotations

import base64
import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")  # Headless-safe rendering on companion computers, servers, and Windows threads
import matplotlib.pyplot as plt
import numpy as np

from .ardupilot_mavlink import TelemetrySnapshot
from .config import AnalyticsConfig, OutputConfig
from .geo_projection import AerialGeoProjector
from .traffic_analytics import TrafficAnalyticsEngine

logger = logging.getLogger(__name__)


class TrafficDeliverablesExporter:
    """Manages live annotated video recording and generates end-of-session reports, charts, dashboard & GeoJSON."""

    def __init__(
        self,
        output_cfg: OutputConfig,
        analytics_cfg: AnalyticsConfig,
        frame_width: int,
        frame_height: int,
        fps: float,
    ) -> None:
        self.out_cfg = output_cfg
        self.ana_cfg = analytics_cfg
        self.width = frame_width
        self.height = frame_height
        self.fps = max(1.0, min(120.0, fps))

        stamp = output_cfg.session_name or datetime.now().strftime("traffic_%Y%m%d_%H%M%S")
        self.session_dir = Path(output_cfg.output_dir) / stamp
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.video_path: Optional[Path] = None
        self._video_writer: Optional[cv2.VideoWriter] = None
        self.recording_enabled = bool(output_cfg.record_video)

        if self.recording_enabled:
            self._init_video_writer()

        logger.info("Traffic deliverables directory: %s", self.session_dir.resolve())

    def _init_video_writer(self) -> None:
        mp4_path = self.session_dir / "annotated_traffic.mp4"
        writer = cv2.VideoWriter(
            str(mp4_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (self.width, self.height),
        )
        if writer.isOpened():
            self._video_writer = writer
            self.video_path = mp4_path
            return

        avi_path = self.session_dir / "annotated_traffic.avi"
        writer_avi = cv2.VideoWriter(
            str(avi_path),
            cv2.VideoWriter_fourcc(*"XVID"),
            self.fps,
            (self.width, self.height),
        )
        if writer_avi.isOpened():
            self._video_writer = writer_avi
            self.video_path = avi_path

    def toggle_recording(self) -> bool:
        self.recording_enabled = not self.recording_enabled
        if self.recording_enabled and self._video_writer is None:
            self._init_video_writer()
        return self.recording_enabled

    def write_video_frame(self, annotated_frame: np.ndarray) -> None:
        if not self.recording_enabled or self._video_writer is None:
            return
        if annotated_frame.shape[1] != self.width or annotated_frame.shape[0] != self.height:
            annotated_frame = cv2.resize(annotated_frame, (self.width, self.height))
        self._video_writer.write(annotated_frame)

    def finalize_and_export(
        self,
        engine: TrafficAnalyticsEngine,
        geo_projector: AerialGeoProjector,
        reference_telemetry: TelemetrySnapshot,
    ) -> Dict[str, Path]:
        """Close video stream and write all CSV, JSON, PNG chart, HTML dashboard, and QGIS GeoJSON deliverables."""
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

        exported: Dict[str, Path] = {}
        if self.video_path is not None and self.video_path.exists():
            exported["annotated_video"] = self.video_path

        crossings_csv = self._write_crossings_csv(engine)
        exported["line_crossings_csv"] = crossings_csv

        ts_csv = self._write_timeseries_csv(engine)
        exported["timeseries_csv"] = ts_csv

        clusters = engine.cluster_trajectories()
        report_payload = self._build_report_payload(engine, clusters, reference_telemetry)
        report_json = self.session_dir / "traffic_report.json"
        report_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        exported["traffic_report_json"] = report_json

        chart_path: Optional[Path] = None
        if self.out_cfg.generate_charts:
            chart_path = self.session_dir / "traffic_timeseries_charts.png"
            self._render_matplotlib_charts(engine, clusters, chart_path)
            exported["charts_png"] = chart_path

        if self.out_cfg.generate_html_dashboard:
            html_path = self.session_dir / "traffic_dashboard.html"
            self._write_html_dashboard(report_payload, chart_path, html_path)
            exported["dashboard_html"] = html_path

        if self.out_cfg.export_qgis_geojson:
            geojson_path = self.session_dir / "traffic_geodata.geojson"
            self._write_qgis_geojson(engine, geo_projector, reference_telemetry, geojson_path)
            exported["qgis_geojson"] = geojson_path

        logger.info("Exported %d traffic deliverables to %s", len(exported), self.session_dir.resolve())
        return exported

    def _write_crossings_csv(self, engine: TrafficAnalyticsEngine) -> Path:
        path = self.session_dir / "line_crossings.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "timestamp_utc",
                    "line_name",
                    "direction",
                    "track_id",
                    "vehicle_class",
                    "speed_kmh",
                    "pixel_x",
                    "pixel_y",
                    "est_lat",
                    "est_lon",
                ]
            )
            for evt in engine.crossing_events:
                w.writerow(
                    [
                        evt.iso_utc,
                        evt.line_name,
                        evt.direction,
                        evt.track_id,
                        evt.category,
                        f"{evt.speed_kmh:.2f}",
                        f"{evt.pixel_xy[0]:.1f}",
                        f"{evt.pixel_xy[1]:.1f}",
                        f"{evt.lat:.7f}" if evt.lat is not None else "",
                        f"{evt.lon:.7f}" if evt.lon is not None else "",
                    ]
                )
        return path

    def _write_timeseries_csv(self, engine: TrafficAnalyticsEngine) -> Path:
        path = self.session_dir / "timeseries_flow_congestion.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "elapsed_s",
                    "timestamp_utc",
                    "active_vehicles",
                    "cumulative_line_counts",
                    "rolling_flow_veh_per_min",
                    "mean_speed_kmh",
                    "peak_zone_occupancy_pct",
                    "peak_queue_length_m",
                    "total_queued_vehicles",
                    "overall_congestion",
                ]
            )
            for s in engine.timeseries:
                w.writerow(
                    [
                        s.elapsed_s,
                        s.iso_utc,
                        s.active_vehicles,
                        s.cumulative_line_counts,
                        s.rolling_flow_veh_per_min,
                        s.mean_speed_kmh,
                        s.peak_zone_occupancy_pct,
                        s.peak_queue_length_m,
                        s.total_queued_vehicles,
                        s.overall_congestion,
                    ]
                )
        return path

    def _build_report_payload(
        self,
        engine: TrafficAnalyticsEngine,
        clusters: Sequence[ Any ],
        tel: TelemetrySnapshot,
    ) -> Dict[str, Any]:
        detected_by_cls = engine.unique_detected_counts_by_class()
        crossed_by_cls = engine.unique_line_crossed_counts_by_class()
        turns = engine.turning_summary_counts()

        peak_flow = max((s.rolling_flow_veh_per_min for s in engine.timeseries), default=0.0)
        avg_speed = (
            float(np.mean([s.mean_speed_kmh for s in engine.timeseries if s.active_vehicles > 0]))
            if any(s.active_vehicles > 0 for s in engine.timeseries)
            else 0.0
        )
        peak_occ = max((s.peak_zone_occupancy_pct for s in engine.timeseries), default=0.0)
        peak_queue_m = max((s.peak_queue_length_m for s in engine.timeseries), default=0.0)

        cong_dist: Dict[str, int] = {"FREE_FLOW": 0, "MODERATE": 0, "HEAVY": 0, "GRIDLOCK": 0}
        for s in engine.timeseries:
            cong_dist[s.overall_congestion] = cong_dist.get(s.overall_congestion, 0) + 1

        line_breakdown = {}
        for spec in self.ana_cfg.counting_lines:
            st = engine._line_totals.get(spec.name, {})
            line_breakdown[spec.name] = {
                "total": st.get("total", 0),
                "forward": st.get("forward", 0),
                "reverse": st.get("reverse", 0),
                "by_class": st.get("by_class", {}),
            }

        return {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "uav_observation_reference": {
                "lat": round(tel.lat, 7),
                "lon": round(tel.lon, 7),
                "alt_rel_m": round(tel.alt_rel_m, 2),
                "yaw_deg": round(tel.yaw_deg, 2),
                "flight_mode": tel.flight_mode,
            },
            "summary_kpis": {
                "total_unique_vehicles_detected": sum(detected_by_cls.values()),
                "total_line_crossing_events": len(engine.crossing_events),
                "peak_flow_rate_veh_per_min": round(peak_flow, 2),
                "mean_traffic_speed_kmh": round(avg_speed, 2),
                "peak_zone_occupancy_pct": round(peak_occ, 2),
                "peak_queue_length_m": round(peak_queue_m, 2),
            },
            "vehicle_counts_by_class": {
                "unique_detected": detected_by_cls,
                "unique_line_crossed": crossed_by_cls,
            },
            "virtual_line_counts": line_breakdown,
            "turning_movements": {
                "summary": turns,
                "records": [
                    {
                        "track_id": r.track_id,
                        "class": r.category,
                        "origin": r.origin_leg,
                        "destination": r.dest_leg,
                        "movement": r.movement,
                        "angle_deg": r.turn_angle_deg,
                        "avg_speed_kmh": r.avg_speed_kmh,
                    }
                    for r in engine.turning_records
                ],
            },
            "congestion_time_distribution_samples": cong_dist,
            "trajectory_clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "vehicle_count": c.member_count,
                    "dominant_movement": c.dominant_movement,
                    "corridor": c.origin_to_dest,
                    "avg_speed_kmh": c.avg_speed_kmh,
                    "representative_path_norm": c.representative_path_norm,
                }
                for c in clusters
            ],
        }

    def _render_matplotlib_charts(
        self,
        engine: TrafficAnalyticsEngine,
        clusters: Sequence[Any],
        out_path: Path,
    ) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        for ax in axes.flat:
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#cbd5e1", labelsize=9)
            for spine in ax.spines.values():
                spine.set_color("#475569")

        ts = engine.timeseries
        times = [s.elapsed_s for s in ts] if ts else [0.0]

        # Panel 1: Traffic Flow Rate (veh/min) & Mean Speed (km/h)
        ax1 = axes[0, 0]
        flows = [s.rolling_flow_veh_per_min for s in ts] if ts else [0.0]
        speeds = [s.mean_speed_kmh for s in ts] if ts else [0.0]
        ax1.plot(times, flows, color="#38bdf8", linewidth=2.2, label="Flow Rate (veh/min)")
        ax1.plot(times, speeds, color="#34d399", linewidth=1.8, linestyle="--", label="Mean Speed (km/h)")
        ax1.set_title("Traffic Flow Rate & Mean Speed Over Time", color="#f8fafc", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Elapsed Time (s)", color="#cbd5e1")
        ax1.set_ylabel("Rate / Speed", color="#cbd5e1")
        ax1.grid(True, color="#334155", alpha=0.5)
        ax1.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.5)

        # Panel 2: Vehicle Counts by Class
        ax2 = axes[0, 1]
        det_cls = engine.unique_detected_counts_by_class()
        crs_cls = engine.unique_line_crossed_counts_by_class()
        cats = ["car", "motorcycle", "bus", "truck", "van", "other_vehicle"]
        labels = ["Car", "Moto", "Bus", "Truck", "Van", "Other"]
        x_idx = np.arange(len(cats))
        w_bar = 0.36
        ax2.bar(x_idx - w_bar / 2, [det_cls.get(c, 0) for c in cats], width=w_bar, color="#60a5fa", label="Unique Detected")
        ax2.bar(x_idx + w_bar / 2, [crs_cls.get(c, 0) for c in cats], width=w_bar, color="#f59e0b", label="Line Crossed")
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(labels)
        ax2.set_title("Vehicle Classification & Line-Crossing Counts", color="#f8fafc", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Vehicle Count", color="#cbd5e1")
        ax2.grid(True, axis="y", color="#334155", alpha=0.5)
        ax2.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.5)

        # Panel 3: Polygonal Zone Occupancy (%) & Queue Length (m)
        ax3 = axes[1, 0]
        occs = [s.peak_zone_occupancy_pct for s in ts] if ts else [0.0]
        queues = [s.peak_queue_length_m for s in ts] if ts else [0.0]
        ax3.fill_between(times, occs, color="#fb7185", alpha=0.25)
        ax3.plot(times, occs, color="#fb7185", linewidth=2.0, label="Peak Zone Occupancy (%)")
        ax3.plot(times, queues, color="#facc15", linewidth=2.0, label="Peak Queue Length (m)")
        ax3.axhline(self.ana_cfg.congestion_moderate_occ_pct, color="#facc15", linestyle=":", alpha=0.6)
        ax3.axhline(self.ana_cfg.congestion_heavy_occ_pct, color="#f97316", linestyle=":", alpha=0.6)
        ax3.set_title("Congestion Indicators: Occupancy & Queue Length", color="#f8fafc", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Elapsed Time (s)", color="#cbd5e1")
        ax3.set_ylabel("% / Meters", color="#cbd5e1")
        ax3.grid(True, color="#334155", alpha=0.5)
        ax3.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.5)

        # Panel 4: Discovered Trajectory Clusters (or Turning Movement Bar Breakdown if <1 cluster)
        ax4 = axes[1, 1]
        if clusters:
            palette = ["#38bdf8", "#fbbf24", "#34d399", "#f472b6", "#a78bfa"]
            for idx, cl in enumerate(clusters):
                pts = np.array(cl.representative_path_norm)
                col = palette[idx % len(palette)]
                lbl = f"C{cl.cluster_id}: {cl.origin_to_dest} ({cl.dominant_movement}, n={cl.member_count})"
                ax4.plot(pts[:, 0], 1.0 - pts[:, 1], color=col, linewidth=2.6, marker="o", markersize=3.5, label=lbl)
                # Arrow head at exit
                ax4.annotate(
                    "",
                    xy=(pts[-1, 0], 1.0 - pts[-1, 1]),
                    xytext=(pts[-2, 0], 1.0 - pts[-2, 1]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2.2),
                )
            ax4.set_xlim(0.0, 1.0)
            ax4.set_ylim(0.0, 1.0)
            ax4.set_title("Clustered Vehicle Movement Corridors", color="#f8fafc", fontsize=11, fontweight="bold")
            ax4.set_xlabel("Normalized Road X", color="#cbd5e1")
            ax4.set_ylabel("Normalized Road Y", color="#cbd5e1")
            ax4.grid(True, color="#334155", alpha=0.5)
            ax4.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.0)
        else:
            turns = engine.turning_summary_counts()
            t_keys = ["STRAIGHT", "LEFT_TURN", "RIGHT_TURN", "U_TURN"]
            ax4.bar(t_keys, [turns.get(k, 0) for k in t_keys], color=["#38bdf8", "#34d399", "#fbbf24", "#fb7185"])
            ax4.set_title("Turning Movement Classification", color="#f8fafc", fontsize=11, fontweight="bold")
            ax4.grid(True, axis="y", color="#334155", alpha=0.5)

        plt.tight_layout(pad=2.0)
        fig.savefig(str(out_path), facecolor=fig.get_facecolor())
        plt.close(fig)

    @staticmethod
    def _write_html_dashboard(
        report: Dict[str, Any],
        chart_path: Optional[Path],
        out_html: Path,
    ) -> None:
        kpis = report["summary_kpis"]
        cls_det = report["vehicle_counts_by_class"]["unique_detected"]
        cls_crs = report["vehicle_counts_by_class"]["unique_line_crossed"]
        lines = report["virtual_line_counts"]
        turns = report["turning_movements"]["summary"]
        clusters = report["trajectory_clusters"]

        chart_img_tag = ""
        if chart_path is not None and chart_path.exists():
            b64 = base64.b64encode(chart_path.read_bytes()).decode("ascii")
            chart_img_tag = f'<img src="data:image/png;base64,{b64}" alt="Traffic Charts" style="width:100%;border-radius:10px;border:1px solid #334155;"/>'

        cls_rows = "".join(
            f"<tr><td>{k.upper()}</td><td>{cls_det.get(k, 0)}</td><td>{cls_crs.get(k, 0)}</td></tr>"
            for k in ("car", "motorcycle", "bus", "truck", "van", "other_vehicle")
        )
        line_rows = "".join(
            f"<tr><td>{ln}</td><td>{d['total']}</td><td>{d['forward']}</td><td>{d['reverse']}</td></tr>"
            for ln, d in lines.items()
        )
        cluster_rows = "".join(
            f"<tr><td>Cluster #{c['cluster_id']}</td><td>{c['corridor']}</td><td>{c['dominant_movement']}</td><td>{c['vehicle_count']}</td><td>{c['avg_speed_kmh']} km/h</td></tr>"
            for c in clusters
        ) or '<tr><td colspan="5">No completed corridor trajectories yet</td></tr>'

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>UAV Aerial Traffic Monitoring Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:28px; }}
  h1, h2 {{ color:#f8fafc; margin-top:0; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:16px; margin-bottom:24px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; }}
  .kpi-val {{ font-size:1.8rem; font-weight:700; color:#38bdf8; margin-top:6px; }}
  .two-col {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(380px, 1fr)); gap:20px; margin-top:22px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.92rem; }}
  th, td {{ text-align:left; padding:9px 10px; border-bottom:1px solid #334155; }}
  th {{ color:#94a3b8; font-weight:600; }}
</style>
</head>
<body>
  <h1>UAV Aerial Vehicle Detection &amp; Traffic Monitoring Report</h1>
  <p style="color:#94a3b8;">Generated UTC: {report['generated_utc']} &nbsp;|&nbsp; UAV Reference GPS: ({report['uav_observation_reference']['lat']}, {report['uav_observation_reference']['lon']}) @ {report['uav_observation_reference']['alt_rel_m']}m AGL</p>

  <div class="grid">
    <div class="card"><div>Unique Vehicles Detected</div><div class="kpi-val">{kpis['total_unique_vehicles_detected']}</div></div>
    <div class="card"><div>Virtual Line Crossings</div><div class="kpi-val">{kpis['total_line_crossing_events']}</div></div>
    <div class="card"><div>Peak Flow Rate</div><div class="kpi-val">{kpis['peak_flow_rate_veh_per_min']} <span style="font-size:0.9rem;">veh/min</span></div></div>
    <div class="card"><div>Mean Traffic Speed</div><div class="kpi-val">{kpis['mean_traffic_speed_kmh']} <span style="font-size:0.9rem;">km/h</span></div></div>
    <div class="card"><div>Peak Zone Occupancy</div><div class="kpi-val">{kpis['peak_zone_occupancy_pct']}%</div></div>
    <div class="card"><div>Peak Queue Length</div><div class="kpi-val">{kpis['peak_queue_length_m']} m</div></div>
  </div>

  {chart_img_tag}

  <div class="two-col">
    <div class="card">
      <h2>Counts by Vehicle Class</h2>
      <table><thead><tr><th>Class</th><th>Unique Detected</th><th>Line Crossed</th></tr></thead><tbody>{cls_rows}</tbody></table>
    </div>
    <div class="card">
      <h2>Virtual Counting Gates</h2>
      <table><thead><tr><th>Line Gate</th><th>Total</th><th>Forward (+)</th><th>Reverse (-)</th></tr></thead><tbody>{line_rows}</tbody></table>
      <h2 style="margin-top:18px;">Turning Movements</h2>
      <p>Straight: <b>{turns.get('STRAIGHT', 0)}</b> &nbsp;|&nbsp; Left: <b>{turns.get('LEFT_TURN', 0)}</b> &nbsp;|&nbsp; Right: <b>{turns.get('RIGHT_TURN', 0)}</b> &nbsp;|&nbsp; U-Turn: <b>{turns.get('U_TURN', 0)}</b></p>
    </div>
  </div>

  <div class="card" style="margin-top:20px;">
    <h2>Clustered Movement Corridors</h2>
    <table><thead><tr><th>Cluster</th><th>Origin &rarr; Dest</th><th>Movement</th><th>Vehicles</th><th>Avg Speed</th></tr></thead><tbody>{cluster_rows}</tbody></table>
  </div>
</body>
</html>"""
        out_html.write_text(html, encoding="utf-8")

    def _write_qgis_geojson(
        self,
        engine: TrafficAnalyticsEngine,
        geo_projector: AerialGeoProjector,
        tel: TelemetrySnapshot,
        out_geojson: Path,
    ) -> None:
        """Export WGS84 GeoJSON FeatureCollection of counting lines, road zones, and vehicle crossings for QGIS."""
        features: List[Dict[str, Any]] = []

        # 1. Virtual Counting Lines as GeoJSON LineStrings
        for spec in self.ana_cfg.counting_lines:
            g1 = geo_projector.pixel_to_ground(
                (spec.p1_norm[0] * self.width, spec.p1_norm[1] * self.height),
                self.width,
                self.height,
                tel,
            )
            g2 = geo_projector.pixel_to_ground(
                (spec.p2_norm[0] * self.width, spec.p2_norm[1] * self.height),
                self.width,
                self.height,
                tel,
            )
            if g1.valid and g2.valid and g1.lon is not None and g2.lon is not None:
                st = engine._line_totals.get(spec.name, {})
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[round(g1.lon, 7), round(g1.lat, 7)], [round(g2.lon, 7), round(g2.lat, 7)]],
                        },
                        "properties": {
                            "feature_kind": "counting_line",
                            "name": spec.name,
                            "total_count": st.get("total", 0),
                            "forward_count": st.get("forward", 0),
                            "reverse_count": st.get("reverse", 0),
                        },
                    }
                )

        # 2. Road Monitoring Polygons as GeoJSON Polygons
        for pspec in self.ana_cfg.road_polygons:
            ring: List[List[float]] = []
            for pt in pspec.points_norm:
                gp = geo_projector.pixel_to_ground((pt[0] * self.width, pt[1] * self.height), self.width, self.height, tel)
                if gp.valid and gp.lon is not None and gp.lat is not None:
                    ring.append([round(gp.lon, 7), round(gp.lat, 7)])
            if len(ring) >= 3:
                ring.append(ring[0])  # Close GeoJSON linear ring
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Polygon", "coordinates": [ring]},
                        "properties": {"feature_kind": "road_zone", "name": pspec.name},
                    }
                )

        # 3. Vehicle Line Crossings as GeoJSON Points
        for evt in engine.crossing_events:
            if evt.lat is not None and evt.lon is not None:
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [round(evt.lon, 7), round(evt.lat, 7)]},
                        "properties": {
                            "feature_kind": "vehicle_crossing",
                            "timestamp_utc": evt.iso_utc,
                            "line_name": evt.line_name,
                            "direction": evt.direction,
                            "track_id": evt.track_id,
                            "vehicle_class": evt.category,
                            "speed_kmh": evt.speed_kmh,
                        },
                    }
                )

        collection = {"type": "FeatureCollection", "features": features}
        out_geojson.write_text(json.dumps(collection, indent=2), encoding="utf-8")
