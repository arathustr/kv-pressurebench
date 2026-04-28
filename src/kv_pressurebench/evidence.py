from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from . import THESIS, __version__
from .doctor import collect_doctor_report
from .report import generate_report


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=_json_default), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=_json_default) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key), sort_keys=True) if isinstance(row.get(key), (dict, list)) else row.get(key) for key in keys})


def _maybe_write_parquet(path: Path, rows: list[dict[str, Any]]) -> str:
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return "skipped: pandas not installed"
    try:
        frame = pd.DataFrame(rows)
        frame.to_parquet(path, index=False)
    except Exception as exc:  # pragma: no cover - optional dependency path
        return f"failed: {exc!r}"
    return "written"


def _summary_payload(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    completed = sum(1 for item in summaries if item["status"] == "completed")
    failed = len(summaries) - completed
    by_policy: dict[str, dict[str, Any]] = {}
    for item in summaries:
        policy = item["policy"]
        bucket = by_policy.setdefault(
            policy,
            {
                "episodes": 0,
                "completed": 0,
                "failed": 0,
                "peak_kv_gib": 0.0,
                "max_tpot_ms": 0.0,
                "retrieval_correct": 0,
                "probe_count": 0,
            },
        )
        bucket["episodes"] += 1
        bucket["completed"] += int(item["status"] == "completed")
        bucket["failed"] += int(item["status"] != "completed")
        bucket["peak_kv_gib"] = max(bucket["peak_kv_gib"], item["predicted_peak_kv_gib"])
        bucket["max_tpot_ms"] = max(bucket["max_tpot_ms"], item["max_predicted_tpot_ms"])
        bucket["retrieval_correct"] += item["retrieval_correct"]
        bucket["probe_count"] += item["probe_count"]
    for bucket in by_policy.values():
        bucket["retrieval_accuracy"] = None if bucket["probe_count"] == 0 else bucket["retrieval_correct"] / bucket["probe_count"]
    return {
        "episodes": summaries,
        "totals": {
            "episodes": len(summaries),
            "completed": completed,
            "failed": failed,
        },
        "by_policy": by_policy,
    }


def _limitations(backend: str) -> str:
    lines = [
        "# Limitations",
        "",
        "- Simulator metrics are predictions from explicit KV accounting and latency assumptions; they are not hardware measurements.",
        "- Live GPU measurements, when present, are limited to the local model, driver, PyTorch/Transformers version, and generation length recorded in env.json and manifest.json.",
        "- Synthetic traces preserve token shapes and planted retrieval probes, but they do not claim to reproduce semantic difficulty of real agent tasks.",
        "- vLLM and TensorRT-LLM comparisons are optional because support depends on platform, CUDA build, and backend feature availability.",
        "- README-level claims must cite generated files under artifacts/runs/ or results/; ungenerated benchmark numbers are intentionally absent.",
    ]
    if backend != "sim":
        lines.append(f"- Backend `{backend}` may fail before measurement; the failure log is still evidence and should not be hidden.")
    return "\n".join(lines) + "\n"


def write_evidence_package(
    out_dir: str | Path,
    *,
    run_result: dict[str, Any],
    backend: str,
    preset: str,
    command: str,
    results_json: str | Path | None = None,
) -> Path:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    run_id = path.name if path.name else time.strftime("%Y%m%d-%H%M%S")
    manifest = {
        "schema_version": "kvpb.evidence.v1",
        "package_version": __version__,
        "run_id": run_id,
        "created_unix": time.time(),
        "thesis": THESIS,
        "backend": backend,
        "preset": preset,
        "command": command,
        "config": run_result.get("config", {}),
        "artifacts": {
            "manifest": "manifest.json",
            "env": "env.json",
            "metrics_jsonl": "metrics.jsonl",
            "metrics_csv": "metrics.csv",
            "trace_events_jsonl": "trace_events.jsonl",
            "summary": "summary.json",
            "cost_time": "cost_time.json",
            "limitations": "limitations.md",
            "report": "report.md",
        },
    }
    metrics = list(run_result.get("metrics", []))
    trace_events = list(run_result.get("trace_events", []))
    summaries = list(run_result.get("summaries", []))
    summary = _summary_payload(summaries)
    cost_time = run_result.get("cost_time", {})

    _write_json(path / "manifest.json", manifest)
    _write_json(path / "env.json", collect_doctor_report().to_dict())
    _write_json(path / "summary.json", summary)
    _write_json(path / "cost_time.json", cost_time)
    _write_jsonl(path / "metrics.jsonl", metrics)
    _write_jsonl(path / "trace_events.jsonl", trace_events)
    _write_csv(path / "metrics.csv", metrics)
    parquet_status = _maybe_write_parquet(path / "metrics.parquet", metrics)
    (path / "limitations.md").write_text(_limitations(backend), encoding="utf-8")
    evidence_md = [
        "# Evidence Package",
        "",
        f"Run ID: `{run_id}`",
        "",
        f"Thesis: {THESIS}",
        "",
        f"Backend: `{backend}`",
        f"Preset: `{preset}`",
        f"Command: `{command}`",
        f"Metrics parquet: `{parquet_status}`",
        "",
        "Open `report.md` for the generated policy table and plots.",
        "",
    ]
    (path / "evidence.md").write_text("\n".join(evidence_md), encoding="utf-8")
    report_path = generate_report(path)
    manifest["artifacts"]["report"] = report_path.name
    _write_json(path / "manifest.json", manifest)

    if results_json is not None:
        result_path = Path(results_json)
        if not result_path.is_absolute():
            result_path = Path.cwd() / result_path
        compact = {
            "run_id": run_id,
            "backend": backend,
            "preset": preset,
            "manifest": str((path / "manifest.json").resolve()),
            "summary": summary,
            "cost_time": cost_time,
        }
        _write_json(result_path, compact)
    return path

