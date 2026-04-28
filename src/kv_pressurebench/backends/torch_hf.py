from __future__ import annotations

import time
import traceback
from typing import Any

from ..fixtures import generate_fixture
from ..models import model_spec_from_hf_config
from ..simulate import RunConfig


def _failure_result(config: RunConfig, reason: str, detail: str = "") -> dict[str, Any]:
    return {
        "config": config.to_dict(),
        "metrics": [],
        "trace_events": [],
        "summaries": [
            {
                "backend": "torch_hf",
                "preset": config.preset_name,
                "trace": ",".join(config.traces),
                "policy": "full_gpu",
                "policy_description": "Transformers generate() with default full KV cache.",
                "status": "failed",
                "fail_reason": reason,
                "detail": detail,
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
                "cost_unit": "local_wall_seconds",
            }
        ],
        "cost_time": {
            "backend": "torch_hf",
            "wall_time_s": 0.0,
            "gpu_model": config.hardware.name,
            "gpu_memory_gb": config.hardware.gpu_memory_gb,
            "tokens_processed": 0,
            "episodes_completed": 0,
            "episodes_failed": 1,
            "cost_unit": "local_wall_seconds",
            "failure": reason,
        },
    }


def run_torch_hf(config: RunConfig, *, model_name: str, max_new_tokens: int) -> dict[str, Any]:
    """Run a tiny live smoke measurement through Hugging Face Transformers.

    This backend is intentionally conservative. It measures one short prompt and
    records failure as evidence when torch/transformers/model download/CUDA are
    unavailable.
    """

    started = time.perf_counter()
    try:
        import torch  # type: ignore
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as exc:
        return _failure_result(config, "torch or transformers is not importable", repr(exc))

    fixture = generate_fixture(config.traces[0], seed=config.seed, scale="tiny")
    trace_events = [event.to_dict() for event in fixture.events]
    prompt = (
        "KV PressureBench live smoke. Answer with the stable fact labels only.\n"
        + "\n".join(
            f"{event.kind}:{event.tokens}:{event.fact_id or event.content_hash}"
            for event in fixture.events[: min(14, len(fixture.events))]
        )
    )
    try:
        hf_config = AutoConfig.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        model.to(device)
        model.eval()
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[-1])
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        generated_tokens = int(output.shape[-1] - input_tokens)
        peak_memory = int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
        reserved_memory = int(torch.cuda.max_memory_reserved()) if device == "cuda" else 0
        spec = model_spec_from_hf_config(hf_config, dtype_bytes=2, parameter_bytes=0).to_dict()
    except Exception as exc:  # pragma: no cover - environment/model dependent
        return _failure_result(config, "torch_hf live run failed", traceback.format_exc() or repr(exc))

    tpot_ms = None if generated_tokens <= 0 else (elapsed / generated_tokens) * 1000.0
    summary = {
        "backend": "torch_hf",
        "preset": config.preset_name,
        "trace": fixture.name,
        "policy": "full_gpu",
        "policy_description": "Transformers generate() with default full KV cache.",
        "status": "completed",
        "fail_reason": "",
        "processed_events": len(fixture.events),
        "trace_events": len(fixture.events),
        "tokens_processed": input_tokens + generated_tokens,
        "trace_total_tokens": fixture.total_tokens,
        "predicted_peak_kv_bytes": peak_memory,
        "predicted_peak_kv_gib": peak_memory / float(1024**3),
        "peak_live_kv_tokens": input_tokens + generated_tokens,
        "max_predicted_tpot_ms": tpot_ms or 0.0,
        "stall_events": 0,
        "probe_count": 0,
        "retrieval_correct": 0,
        "retrieval_accuracy": None,
        "predicted_wall_time_s": elapsed,
        "gpu_seconds": elapsed if device == "cuda" else 0.0,
        "cost_unit": "local_wall_seconds",
        "observed_cuda_peak_allocated_bytes": peak_memory,
        "observed_cuda_peak_reserved_bytes": reserved_memory,
        "device": device,
        "hf_model_config": spec,
    }
    metrics = [
        {
            "backend": "torch_hf",
            "preset": config.preset_name,
            "trace": fixture.name,
            "policy": "full_gpu",
            "event_index": 0,
            "event_kind": "live_generate",
            "event_tokens": input_tokens,
            "cumulative_tokens": input_tokens + generated_tokens,
            "live_kv_tokens": input_tokens + generated_tokens,
            "predicted_kv_bytes": peak_memory,
            "predicted_kv_gib": peak_memory / float(1024**3),
            "available_kv_bytes": config.hardware.available_kv_bytes(config.model),
            "available_kv_gib": config.hardware.available_kv_bytes(config.model) / float(1024**3),
            "kv_pressure_ratio": 0.0,
            "predicted_tpot_ms": tpot_ms,
            "extra_latency_ms": 0.0,
            "kv_byte_scale": 1.0,
            "retrieval_fact_id": None,
            "retrieval_correct": None,
            "status": "ok",
            "policy_metadata": {"model": model_name, "device": device},
            "observed_cuda_peak_allocated_bytes": peak_memory,
            "observed_cuda_peak_reserved_bytes": reserved_memory,
            "generated_tokens": generated_tokens,
        }
    ]
    return {
        "config": config.to_dict() | {"live_model": model_name},
        "metrics": metrics,
        "summaries": [summary],
        "trace_events": trace_events,
        "cost_time": {
            "backend": "torch_hf",
            "wall_time_s": time.perf_counter() - started,
            "gpu_model": config.hardware.name,
            "gpu_memory_gb": config.hardware.gpu_memory_gb,
            "tokens_processed": input_tokens + generated_tokens,
            "episodes_completed": 1,
            "episodes_failed": 0,
            "cost_unit": "local_wall_seconds",
            "device": device,
            "model": model_name,
        },
    }

