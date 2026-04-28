from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

from . import THESIS, __version__
from .doctor import collect_doctor_report


RAW_FILES = (
    "manifest.json",
    "env.json",
    "summary.json",
    "cost_time.json",
    "metrics.jsonl",
    "metrics.csv",
    "trace_events.jsonl",
    "limitations.md",
    "report.md",
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _round(value: Any, digits: int = 6) -> Any:
    if isinstance(value, float):
        return round(value, digits)
    return value


def _as_path(value: str | Path) -> Path:
    return Path(value).resolve()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _load_run(run_dir: Path) -> dict[str, Any]:
    manifest = _read_json(run_dir / "manifest.json")
    summary = _read_json(run_dir / "summary.json")
    cost_time = _read_json(run_dir / "cost_time.json")
    env = _read_json(run_dir / "env.json")
    return {
        "run_dir": run_dir,
        "run_id": str(manifest["run_id"]),
        "manifest": manifest,
        "summary": summary,
        "cost_time": cost_time,
        "env": env,
    }


def _policy_descriptions(summary: dict[str, Any]) -> dict[str, str]:
    descriptions: dict[str, str] = {}
    for episode in summary.get("episodes", []):
        policy = str(episode.get("policy", ""))
        if policy and policy not in descriptions:
            descriptions[policy] = str(episode.get("policy_description", ""))
    return descriptions


def _benchmark_rows(runs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        descriptions = _policy_descriptions(run["summary"])
        for policy, item in sorted(run["summary"].get("by_policy", {}).items()):
            rows.append(
                {
                    "run_id": run["run_id"],
                    "preset": run["manifest"]["preset"],
                    "backend": run["manifest"]["backend"],
                    "policy": policy,
                    "policy_description": descriptions.get(policy, ""),
                    "episodes": item["episodes"],
                    "completed": item["completed"],
                    "failed": item["failed"],
                    "peak_kv_gib": _round(item["peak_kv_gib"], 6),
                    "max_tpot_ms": _round(item["max_tpot_ms"], 6),
                    "retrieval_accuracy": _round(item["retrieval_accuracy"]),
                    "source": _display_path(run["run_dir"] / "summary.json"),
                }
            )
    return rows


def _find_ablation_run(runs: list[dict[str, Any]], requested: str | None) -> dict[str, Any]:
    if requested:
        requested_path = _as_path(requested)
        for run in runs:
            if run["run_dir"] == requested_path:
                return run
            if run["run_id"] == requested:
                return run
    for preferred in ("pressure-boundary", "smoke", "dry-smoke"):
        for run in runs:
            if run["run_id"] == preferred:
                return run
    return runs[0]


def _ablation_payload(run: dict[str, Any]) -> dict[str, Any]:
    by_policy = run["summary"].get("by_policy", {})
    descriptions = _policy_descriptions(run["summary"])
    baseline = by_policy.get("full_gpu")
    baseline_completed = baseline["completed"] if baseline else 0
    baseline_failed = baseline["failed"] if baseline else 0
    baseline_peak = baseline["peak_kv_gib"] if baseline else 0.0
    baseline_tpot = baseline["max_tpot_ms"] if baseline else 0.0
    baseline_accuracy = baseline.get("retrieval_accuracy") if baseline else None

    rows = []
    for policy, item in sorted(by_policy.items()):
        accuracy = item.get("retrieval_accuracy")
        if baseline_accuracy is None or accuracy is None:
            accuracy_delta = None
        else:
            accuracy_delta = accuracy - baseline_accuracy
        rows.append(
            {
                "policy": policy,
                "role": "baseline" if policy == "full_gpu" else "ablation",
                "policy_description": descriptions.get(policy, ""),
                "episodes": item["episodes"],
                "completed": item["completed"],
                "failed": item["failed"],
                "completion_rate": _round(item["completed"] / item["episodes"] if item["episodes"] else None),
                "peak_kv_gib": _round(item["peak_kv_gib"], 6),
                "max_tpot_ms": _round(item["max_tpot_ms"], 6),
                "retrieval_accuracy": _round(accuracy),
                "delta_completed_vs_full_gpu": item["completed"] - baseline_completed,
                "delta_failed_vs_full_gpu": item["failed"] - baseline_failed,
                "delta_peak_kv_gib_vs_full_gpu": _round(item["peak_kv_gib"] - baseline_peak, 6),
                "delta_max_tpot_ms_vs_full_gpu": _round(item["max_tpot_ms"] - baseline_tpot, 6),
                "delta_retrieval_accuracy_vs_full_gpu": _round(accuracy_delta),
            }
        )
    return {
        "schema_version": "kvpb.ablation.v1",
        "package_version": __version__,
        "thesis": THESIS,
        "control_variable": "KV residency policy",
        "fixed_variables": [
            "trace fixture",
            "trace scale",
            "model KV accounting spec",
            "hardware memory budget",
            "batch size",
            "generation token count",
            "seed",
        ],
        "baseline_policy": "full_gpu",
        "source_run_id": run["run_id"],
        "source_summary": _display_path(run["run_dir"] / "summary.json"),
        "rows": rows,
    }


def _key_results(summary: dict[str, Any], ablation: dict[str, Any]) -> dict[str, Any]:
    rows = ablation["rows"]
    full_gpu = next((row for row in rows if row["policy"] == "full_gpu"), None)
    completed_all = [row["policy"] for row in rows if row["episodes"] and row["completed"] == row["episodes"]]
    perfect_retrieval = [row["policy"] for row in rows if row.get("retrieval_accuracy") == 1.0]
    return {
        "ablation_source_run_id": ablation["source_run_id"],
        "full_gpu": full_gpu,
        "policies_completed_all_episodes": completed_all,
        "policies_with_perfect_retrieval": perfect_retrieval,
        "result_files": {
            "summary": "results/summary.json",
            "ablation": "results/ablation.json",
            "environment": "results/environment.json",
            "raw": "results/raw/",
        },
        "source_run_count": len(summary["source_runs"]),
    }


def _copy_raw_files(runs: Iterable[dict[str, Any]], results_dir: Path) -> None:
    raw_root = results_dir / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    for run in runs:
        dest = raw_root / run["run_id"]
        dest.mkdir(parents=True, exist_ok=True)
        for name in RAW_FILES:
            source = run["run_dir"] / name
            if source.exists():
                shutil.copy2(source, dest / name)


def _run_pass_fail(run: dict[str, Any]) -> str:
    totals = run["summary"].get("totals", {})
    completed = int(totals.get("completed", 0))
    failed = int(totals.get("failed", 0))
    episodes = int(totals.get("episodes", 0))
    backend = str(run["manifest"].get("backend", ""))
    if episodes == 0:
        return "failed: no episodes recorded"
    if backend != "sim" and failed:
        reason = run["summary"].get("episodes", [{}])[0].get("fail_reason", "backend failed")
        return f"recorded_failure: {reason}"
    if completed:
        return f"passed: {completed}/{episodes} episodes completed, {failed} failed as benchmark outcomes"
    return f"failed: {failed}/{episodes} episodes failed"


def _hardware_notes(environment: dict[str, Any]) -> list[str]:
    doctor = environment["collector_environment"]
    smi = doctor.get("nvidia_smi", {})
    notes: list[str] = []
    if smi.get("available") and smi.get("gpus"):
        gpu = smi["gpus"][0]
        notes.append(
            f"{gpu.get('name')} with {gpu.get('memory_total_mib')} MiB VRAM, driver {gpu.get('driver_version')}"
        )
    else:
        notes.append(f"nvidia-smi unavailable: {smi.get('reason', 'unknown reason')}")
    optional = doctor.get("optional_packages", {})
    missing = [name for name, available in sorted(optional.items()) if not available]
    if missing:
        notes.append("Missing optional live backend packages: " + ", ".join(missing))
    return notes


def collect_results_package(
    run_dirs: Iterable[str | Path],
    *,
    results_dir: str | Path = "results",
    ablation_run: str | None = None,
    benchmark_summary_json: str | Path | None = None,
    extra_commands: Iterable[str] = (),
    unit_tests_status: str = "",
    doctor_status: str = "",
) -> dict[str, Any]:
    results_path = Path(results_dir)
    runs = [_load_run(_as_path(run_dir)) for run_dir in run_dirs]
    if not runs:
        raise ValueError("at least one run directory is required")

    source_runs = [
        {
            "run_id": run["run_id"],
            "path": _display_path(run["run_dir"]),
            "backend": run["manifest"]["backend"],
            "preset": run["manifest"]["preset"],
            "command": run["manifest"].get("command", ""),
            "totals": run["summary"].get("totals", {}),
            "cost_time": run["cost_time"],
        }
        for run in runs
    ]
    summary = {
        "schema_version": "kvpb.summary.v1",
        "package_version": __version__,
        "thesis": THESIS,
        "generated_unix": time.time(),
        "source_runs": source_runs,
        "benchmark_table": _benchmark_rows(runs),
    }
    ablation = _ablation_payload(_find_ablation_run(runs, ablation_run))
    summary["key_results"] = _key_results(summary, ablation)

    environment = {
        "schema_version": "kvpb.environment.v1",
        "package_version": __version__,
        "generated_unix": summary["generated_unix"],
        "collector_environment": collect_doctor_report().to_dict(),
        "source_run_envs": {run["run_id"]: run["env"] for run in runs},
    }
    environment["hardware_notes"] = _hardware_notes(environment)

    _write_json(results_path / "summary.json", summary)
    _write_json(results_path / "ablation.json", ablation)
    _write_json(results_path / "environment.json", environment)
    _copy_raw_files(runs, results_path)

    run_status = {run["run_id"]: _run_pass_fail(run) for run in runs}
    if unit_tests_status:
        run_status["unit_tests"] = unit_tests_status
    if doctor_status:
        run_status["doctor"] = doctor_status
    commands = list(extra_commands)
    commands.extend(run["manifest"].get("command", "") for run in runs if run["manifest"].get("command"))
    commands = list(dict.fromkeys(commands))
    benchmark_summary = {
        "schema_version": "hotforge.benchmark_summary.v1",
        "project": "kv-pressurebench",
        "generated_unix": summary["generated_unix"],
        "commands_run": commands,
        "pass_fail": run_status,
        "key_results": summary["key_results"],
        "hardware_notes": environment["hardware_notes"],
        "remaining_risks": [
            "Simulator latency is an explicit prediction, not measured throughput.",
            "The torch_hf live probe recorded an environment failure when torch or transformers was unavailable.",
            "vLLM and TensorRT-LLM remain optional platform-dependent backends and are not measured here.",
            "Built-in model specs are KV-accounting approximations unless replaced by live backend config reads.",
        ],
    }
    if benchmark_summary_json is not None:
        _write_json(Path(benchmark_summary_json), benchmark_summary)

    return {
        "summary": summary,
        "ablation": ablation,
        "environment": environment,
        "benchmark_summary": benchmark_summary,
    }
