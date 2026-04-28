from __future__ import annotations

import math

from .models import HardwareSpec, ModelSpec


def round_up_to_block(tokens: int, block_size: int) -> int:
    if tokens <= 0:
        return 0
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    return int(math.ceil(tokens / block_size) * block_size)


def kv_bytes_for_tokens(
    tokens: int,
    model: ModelSpec,
    *,
    block_size: int = 16,
    batch_size: int = 1,
    paging_overhead: float = 1.0,
    kv_byte_scale: float = 1.0,
) -> int:
    allocated_tokens = round_up_to_block(tokens, block_size)
    raw = allocated_tokens * batch_size * model.kv_bytes_per_token
    return int(math.ceil(raw * paging_overhead * kv_byte_scale))


def kv_capacity_tokens(
    model: ModelSpec,
    hardware: HardwareSpec,
    *,
    block_size: int = 16,
    batch_size: int = 1,
    paging_overhead: float = 1.0,
    kv_byte_scale: float = 1.0,
) -> int:
    available = hardware.available_kv_bytes(model)
    per_token = model.kv_bytes_per_token * batch_size * paging_overhead * kv_byte_scale
    if per_token <= 0:
        raise ValueError("per-token KV cost must be positive")
    raw_tokens = int(available // per_token)
    return (raw_tokens // block_size) * block_size


def bytes_to_gib(value: int | float) -> float:
    return float(value) / float(1024**3)


def predict_tpot_ms(
    live_kv_tokens: int,
    kv_bytes: int,
    available_kv_bytes: int,
    *,
    base_ms: float,
    ms_per_1k_kv_tokens: float,
    extra_latency_ms: float = 0.0,
) -> float:
    pressure_ratio = 0.0 if available_kv_bytes <= 0 else kv_bytes / available_kv_bytes
    cliff = 0.0
    if pressure_ratio > 0.85:
        cliff = ((pressure_ratio - 0.85) * 100.0) ** 2 * 0.02
    return base_ms + (live_kv_tokens / 1000.0) * ms_per_1k_kv_tokens + extra_latency_ms + cliff
