from __future__ import annotations

import importlib.util
from typing import Any

from ..simulate import RunConfig


def run_vllm_probe(config: RunConfig, *, model_name: str | None = None) -> dict[str, Any]:
    available = importlib.util.find_spec("vllm") is not None
    reason = "" if available else "vllm is not installed or not importable in this environment"
    return {
        "config": config.to_dict() | {"live_model": model_name, "feature_probe_only": True},
        "metrics": [],
        "trace_events": [],
        "summaries": [
            {
                "backend": "vllm",
                "preset": config.preset_name,
                "trace": ",".join(config.traces),
                "policy": "backend_feature_probe",
                "policy_description": "vLLM feature detection; no hidden fallback benchmark.",
                "status": "completed" if available else "failed",
                "fail_reason": reason,
                "processed_events": 0,
                "trace_events": 0,
                "tokens_processed": 0,
                "trace_total_tokens": 0,
                "predicted_peak_kv_bytes": 0,
                "predicted_peak_kv_gib": 0.0,
                "peak_live_kv_tokens": 0,
                "max_predicted_tpot_ms": 0.0,
                "stall_events": 0,
                "probe_count": 0,
                "retrieval_correct": 0,
                "retrieval_accuracy": None,
                "predicted_wall_time_s": 0.0,
                "gpu_seconds": 0.0,
                "cost_unit": "feature_probe",
            }
        ],
        "cost_time": {
            "backend": "vllm",
            "wall_time_s": 0.0,
            "gpu_model": config.hardware.name,
            "gpu_memory_gb": config.hardware.gpu_memory_gb,
            "tokens_processed": 0,
            "episodes_completed": int(available),
            "episodes_failed": int(not available),
            "cost_unit": "feature_probe",
            "failure": reason,
        },
    }

