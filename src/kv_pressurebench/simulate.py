from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from .accounting import bytes_to_gib, kv_bytes_for_tokens, predict_tpot_ms
from .fixtures import TraceEvent, TraceFixture, generate_fixture
from .models import BenchPreset, HardwareSpec, ModelSpec, get_model_spec, get_preset
from .policies import POLICY_DESCRIPTIONS, KVPolicy, create_policy


DEFAULT_POLICIES = (
    "full_gpu",
    "naive_truncate",
    "summary_evict",
    "sliding_window",
    "cpu_offload_sim",
    "quantized_kv_sim",
)


@dataclass(frozen=True)
class RunConfig:
    preset_name: str
    backend: str
    policies: tuple[str, ...]
    traces: tuple[str, ...]
    trace_scale: str
    seed: int
    model: ModelSpec
    hardware: HardwareSpec
    block_size: int
    batch_size: int
    paging_overhead: float
    generation_tokens: int
    base_tpot_ms: float
    tpot_ms_per_1k_kv_tokens: float
    stall_tpot_ms: float
    window_tokens: int | None = None
    summary_budget_tokens: int = 1024
    max_events: int | None = None
    command: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["model"] = self.model.to_dict()
        data["hardware"] = self.hardware.to_dict()
        return data


def build_run_config(
    *,
    preset_name: str,
    backend: str = "sim",
    policies: Iterable[str] | None = None,
    model_name: str | None = None,
    trace_scale: str | None = None,
    traces: Iterable[str] | None = None,
    seed: int = 13,
    generation_tokens: int | None = None,
    window_tokens: int | None = None,
    summary_budget_tokens: int = 1024,
    max_events: int | None = None,
    command: str = "",
) -> RunConfig:
    preset: BenchPreset = get_preset(preset_name)
    model = get_model_spec(model_name or preset.model_key)
    return RunConfig(
        preset_name=preset_name,
        backend=backend,
        policies=tuple(policies or DEFAULT_POLICIES),
        traces=tuple(traces or preset.traces),
        trace_scale=trace_scale or preset.trace_scale,
        seed=seed,
        model=model,
        hardware=preset.hardware,
        block_size=preset.block_size,
        batch_size=preset.batch_size,
        paging_overhead=preset.paging_overhead,
        generation_tokens=generation_tokens if generation_tokens is not None else preset.generation_tokens,
        base_tpot_ms=preset.base_tpot_ms,
        tpot_ms_per_1k_kv_tokens=preset.tpot_ms_per_1k_kv_tokens,
        stall_tpot_ms=preset.stall_tpot_ms,
        window_tokens=window_tokens,
        summary_budget_tokens=summary_budget_tokens,
        max_events=max_events,
        command=command,
    )


def _trace_event_rows(fixtures: Iterable[TraceFixture]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fixture in fixtures:
        for event in fixture.events:
            row = event.to_dict()
            row["fixture_seed"] = fixture.seed
            row["fixture_scale"] = fixture.scale
            rows.append(row)
    return rows


def _simulate_policy_on_fixture(
    policy: KVPolicy,
    fixture: TraceFixture,
    config: RunConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    available_kv_bytes = config.hardware.available_kv_bytes(config.model)
    peak_kv_bytes = 0
    peak_live_tokens = 0
    max_tpot_ms = 0.0
    wall_time_s = 0.0
    stall_events = 0
    failed = False
    fail_reason = ""
    probe_count = 0
    probe_correct = 0
    processed_events = 0
    tokens_processed = 0

    events: Iterable[TraceEvent] = fixture.events
    if config.max_events is not None:
        events = fixture.events[: config.max_events]

    for event in events:
        snapshot = policy.observe(event)
        kv_bytes = kv_bytes_for_tokens(
            snapshot.live_kv_tokens,
            config.model,
            block_size=config.block_size,
            batch_size=config.batch_size,
            paging_overhead=config.paging_overhead,
            kv_byte_scale=snapshot.kv_byte_scale,
        )
        peak_kv_bytes = max(peak_kv_bytes, kv_bytes)
        peak_live_tokens = max(peak_live_tokens, snapshot.live_kv_tokens)
        tpot_ms = predict_tpot_ms(
            snapshot.live_kv_tokens,
            kv_bytes,
            available_kv_bytes,
            base_ms=config.base_tpot_ms,
            ms_per_1k_kv_tokens=config.tpot_ms_per_1k_kv_tokens,
            extra_latency_ms=snapshot.extra_latency_ms,
        )
        max_tpot_ms = max(max_tpot_ms, tpot_ms)
        tokens_processed += event.tokens
        processed_events += 1
        is_probe = event.kind == "probe"
        retrieval_correct: bool | None = None
        if is_probe:
            probe_count += 1
            retrieval_correct = policy.has_fact(event.fact_id)
            probe_correct += int(retrieval_correct)

        status = "ok"
        if kv_bytes > available_kv_bytes:
            status = "oom"
            failed = True
            fail_reason = (
                f"predicted KV bytes {kv_bytes} exceed available budget "
                f"{available_kv_bytes} after {tokens_processed} trace tokens"
            )
        elif tpot_ms > config.stall_tpot_ms:
            status = "stall"
            stall_events += 1

        generation_time_s = 0.0
        if is_probe:
            generation_time_s = (config.generation_tokens * tpot_ms) / 1000.0
        ingest_time_s = event.tokens * 0.00005
        wall_time_s += ingest_time_s + generation_time_s

        rows.append(
            {
                "backend": config.backend,
                "preset": config.preset_name,
                "trace": fixture.name,
                "policy": policy.name,
                "event_index": event.index,
                "event_kind": event.kind,
                "event_tokens": event.tokens,
                "cumulative_tokens": tokens_processed,
                "live_kv_tokens": snapshot.live_kv_tokens,
                "predicted_kv_bytes": kv_bytes,
                "predicted_kv_gib": bytes_to_gib(kv_bytes),
                "available_kv_bytes": available_kv_bytes,
                "available_kv_gib": bytes_to_gib(available_kv_bytes),
                "kv_pressure_ratio": 0.0 if available_kv_bytes == 0 else kv_bytes / available_kv_bytes,
                "predicted_tpot_ms": tpot_ms,
                "extra_latency_ms": snapshot.extra_latency_ms,
                "kv_byte_scale": snapshot.kv_byte_scale,
                "retrieval_fact_id": event.fact_id if is_probe else None,
                "retrieval_correct": retrieval_correct,
                "status": status,
                "policy_metadata": snapshot.metadata,
            }
        )
        if failed:
            break

    summary = {
        "backend": config.backend,
        "preset": config.preset_name,
        "trace": fixture.name,
        "policy": policy.name,
        "policy_description": POLICY_DESCRIPTIONS.get(policy.name, ""),
        "status": "failed" if failed else "completed",
        "fail_reason": fail_reason,
        "processed_events": processed_events,
        "trace_events": len(fixture.events if config.max_events is None else fixture.events[: config.max_events]),
        "tokens_processed": tokens_processed,
        "trace_total_tokens": fixture.total_tokens,
        "predicted_peak_kv_bytes": peak_kv_bytes,
        "predicted_peak_kv_gib": bytes_to_gib(peak_kv_bytes),
        "peak_live_kv_tokens": peak_live_tokens,
        "max_predicted_tpot_ms": max_tpot_ms,
        "stall_events": stall_events,
        "probe_count": probe_count,
        "retrieval_correct": probe_correct,
        "retrieval_accuracy": None if probe_count == 0 else probe_correct / probe_count,
        "predicted_wall_time_s": wall_time_s,
        "gpu_seconds": wall_time_s,
        "cost_unit": "simulated_gpu_seconds",
    }
    return rows, summary


def run_simulation(config: RunConfig) -> dict[str, Any]:
    started = time.perf_counter()
    fixtures = [generate_fixture(name, seed=config.seed, scale=config.trace_scale) for name in config.traces]
    metrics: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for policy_name in config.policies:
        for fixture in fixtures:
            policy = create_policy(
                policy_name,
                window_tokens=config.window_tokens,
                summary_budget_tokens=config.summary_budget_tokens,
            )
            rows, summary = _simulate_policy_on_fixture(policy, fixture, config)
            metrics.extend(rows)
            summaries.append(summary)
    elapsed = time.perf_counter() - started
    return {
        "config": config.to_dict(),
        "metrics": metrics,
        "summaries": summaries,
        "trace_events": _trace_event_rows(fixtures),
        "cost_time": {
            "backend": config.backend,
            "wall_time_s": elapsed,
            "gpu_model": config.hardware.name,
            "gpu_memory_gb": config.hardware.gpu_memory_gb,
            "tokens_processed": sum(item["tokens_processed"] for item in summaries),
            "episodes_completed": sum(1 for item in summaries if item["status"] == "completed"),
            "episodes_failed": sum(1 for item in summaries if item["status"] != "completed"),
            "cost_unit": "local_wall_seconds_plus_simulated_gpu_seconds",
        },
    }

