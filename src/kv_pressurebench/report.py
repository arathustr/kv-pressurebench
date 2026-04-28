from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _safe_points(points: Iterable[tuple[float, float]], width: int, height: int, pad: int) -> str:
    pts = list(points)
    if not pts:
        return ""
    xs = [x for x, _ in pts]
    ys = [y for _, y in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1e-9, max_x - min_x)
    span_y = max(1e-9, max_y - min_y)
    rendered = []
    for x, y in pts:
        px = pad + ((x - min_x) / span_x) * (width - 2 * pad)
        py = height - pad - ((y - min_y) / span_y) * (height - 2 * pad)
        rendered.append(f"{px:.1f},{py:.1f}")
    return " ".join(rendered)


def _write_line_svg(path: Path, rows: list[dict[str, Any]], *, y_key: str, title: str) -> None:
    width, height, pad = 900, 420, 48
    colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#0891b2", "#4b5563"]
    groups: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        if row.get("trace") != rows[0].get("trace"):
            continue
        groups.setdefault(str(row["policy"]), []).append((float(row["cumulative_tokens"]), float(row[y_key])))
    lines = []
    legend = []
    for idx, (policy, pts) in enumerate(sorted(groups.items())):
        color = colors[idx % len(colors)]
        points = _safe_points(pts, width, height, pad)
        if not points:
            continue
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}" />')
        legend.append(
            f'<text x="{pad}" y="{26 + idx * 18}" font-size="13" fill="{color}">{policy}</text>'
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="{pad}" y="{height - 12}" font-size="12" fill="#374151">cumulative trace tokens</text>
  <text x="{pad}" y="18" font-size="15" font-weight="700" fill="#111827">{title}</text>
  <line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#9ca3af"/>
  <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#9ca3af"/>
  {''.join(legend)}
  {''.join(lines)}
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def write_plots(run_dir: Path) -> list[Path]:
    metrics = _read_jsonl(run_dir / "metrics.jsonl")
    if not metrics:
        return []
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    kv_path = plots_dir / "kv_bytes_over_time.svg"
    tpot_path = plots_dir / "tpot_over_time.svg"
    _write_line_svg(kv_path, metrics, y_key="predicted_kv_gib", title="Predicted live KV GiB over trace")
    _write_line_svg(tpot_path, metrics, y_key="predicted_tpot_ms", title="Predicted TPOT ms over trace")
    return [kv_path, tpot_path]


def generate_report(run_dir: str | Path) -> Path:
    path = Path(run_dir)
    manifest = _read_json(path / "manifest.json")
    summary = _read_json(path / "summary.json")
    cost_time = _read_json(path / "cost_time.json")
    plots = write_plots(path)

    lines = [
        f"# KV PressureBench Evidence Report",
        "",
        f"Run: `{manifest['run_id']}`",
        "",
        f"Thesis: {manifest['thesis']}",
        "",
        "## Reproducibility",
        "",
        f"- Command: `{manifest.get('command', '')}`",
        f"- Backend: `{manifest['backend']}`",
        f"- Preset: `{manifest['preset']}`",
        f"- Wall time: `{cost_time['wall_time_s']:.3f}s`",
        "",
        "## Policy Summary",
        "",
        "| policy | trace | status | peak KV GiB | max TPOT ms | retrieval | fail reason |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for item in summary["episodes"]:
        retrieval = "n/a" if item["retrieval_accuracy"] is None else f"{item['retrieval_accuracy']:.3f}"
        reason = (item.get("fail_reason") or "").replace("|", "\\|")
        lines.append(
            f"| {item['policy']} | {item['trace']} | {item['status']} | "
            f"{item['predicted_peak_kv_gib']:.3f} | {item['max_predicted_tpot_ms']:.2f} | "
            f"{retrieval} | {reason} |"
        )
    if plots:
        lines.extend(["", "## Plots", ""])
        for plot in plots:
            lines.append(f"- [{plot.name}](plots/{plot.name})")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            (path / "limitations.md").read_text(encoding="utf-8").strip(),
            "",
        ]
    )
    report_path = path / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path

