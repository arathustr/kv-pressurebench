from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque

from .fixtures import TraceEvent


@dataclass(frozen=True)
class Record:
    tokens: int
    kind: str
    fact_id: str | None = None


@dataclass(frozen=True)
class PolicySnapshot:
    policy: str
    total_tokens_seen: int
    live_kv_tokens: int
    retained_facts: tuple[str, ...]
    lost_facts: tuple[str, ...]
    kv_byte_scale: float = 1.0
    extra_latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class KVPolicy:
    name = "base"
    description = "base policy"
    kv_byte_scale = 1.0

    def __init__(self) -> None:
        self.records: Deque[Record] = deque()
        self.active_tokens = 0
        self.total_tokens_seen = 0
        self.retained_facts: set[str] = set()
        self.lost_facts: set[str] = set()

    def observe(self, event: TraceEvent) -> PolicySnapshot:
        self.total_tokens_seen += event.tokens
        self.records.append(Record(tokens=event.tokens, kind=event.kind, fact_id=event.fact_id))
        self.active_tokens += event.tokens
        if event.fact_id and event.kind == "fact":
            self.retained_facts.add(event.fact_id)
        self._enforce()
        return self.snapshot()

    def _enforce(self) -> None:
        return None

    def _remove_record_fact(self, record: Record) -> None:
        if not record.fact_id:
            return
        still_active = any(item.fact_id == record.fact_id for item in self.records)
        if not still_active:
            self.retained_facts.discard(record.fact_id)
            self.lost_facts.add(record.fact_id)

    def _drop_oldest(self) -> Record | None:
        if not self.records:
            return None
        record = self.records.popleft()
        self.active_tokens -= record.tokens
        self._remove_record_fact(record)
        return record

    def _evict_oldest_tokens(self, tokens: int, *, mark_lost: bool = True) -> Record | None:
        if tokens <= 0 or not self.records:
            return None
        record = self.records.popleft()
        removed_tokens = min(tokens, record.tokens)
        self.active_tokens -= removed_tokens
        if removed_tokens == record.tokens:
            if mark_lost:
                self._remove_record_fact(record)
            return record
        remaining = Record(tokens=record.tokens - removed_tokens, kind=record.kind, fact_id=record.fact_id)
        self.records.appendleft(remaining)
        return Record(tokens=removed_tokens, kind=record.kind, fact_id=None)

    def has_fact(self, fact_id: str | None) -> bool:
        return bool(fact_id and fact_id in self.retained_facts)

    @property
    def live_kv_tokens(self) -> int:
        return self.active_tokens

    @property
    def extra_latency_ms(self) -> float:
        return 0.0

    def metadata(self) -> dict[str, Any]:
        return {}

    def snapshot(self) -> PolicySnapshot:
        return PolicySnapshot(
            policy=self.name,
            total_tokens_seen=self.total_tokens_seen,
            live_kv_tokens=max(0, self.live_kv_tokens),
            retained_facts=tuple(sorted(self.retained_facts)),
            lost_facts=tuple(sorted(self.lost_facts)),
            kv_byte_scale=self.kv_byte_scale,
            extra_latency_ms=self.extra_latency_ms,
            metadata=self.metadata(),
        )


class FullGpuPolicy(KVPolicy):
    name = "full_gpu"
    description = "Keep every token's KV cache resident on GPU."


class TruncatePolicy(KVPolicy):
    name = "naive_truncate"
    description = "Keep only the most recent active tokens."

    def __init__(self, *, window_tokens: int = 8192) -> None:
        super().__init__()
        self.window_tokens = window_tokens

    def _enforce(self) -> None:
        while self.active_tokens > self.window_tokens and self.records:
            self._evict_oldest_tokens(self.active_tokens - self.window_tokens)

    def metadata(self) -> dict[str, Any]:
        return {"window_tokens": self.window_tokens}


class SlidingWindowPolicy(TruncatePolicy):
    name = "sliding_window"
    description = "Bound live KV with a larger sliding attention window."

    def __init__(self, *, window_tokens: int = 16384) -> None:
        super().__init__(window_tokens=window_tokens)


class SummaryEvictPolicy(KVPolicy):
    name = "summary_evict"
    description = "Evict old payload tokens into a bounded synthetic summary budget."

    def __init__(self, *, window_tokens: int = 12288, summary_budget_tokens: int = 1024) -> None:
        super().__init__()
        self.window_tokens = window_tokens
        self.summary_budget_tokens = summary_budget_tokens
        self.summary_tokens = 0
        self.summary_facts: set[str] = set()

    @property
    def live_kv_tokens(self) -> int:
        return self.active_tokens + self.summary_tokens

    def has_fact(self, fact_id: str | None) -> bool:
        return bool(fact_id and (fact_id in self.retained_facts or fact_id in self.summary_facts))

    def _summary_room(self) -> int:
        return max(0, self.summary_budget_tokens - self.summary_tokens)

    def _summarize_record(self, record: Record) -> None:
        room = self._summary_room()
        if room <= 0:
            self._remove_record_fact(record)
            return
        if record.fact_id:
            add = min(24, room)
            self.summary_tokens += add
            self.summary_facts.add(record.fact_id)
            self.retained_facts.discard(record.fact_id)
            return
        if record.kind in {"tool", "assistant"} and record.tokens >= 128:
            add = min(max(8, record.tokens // 32), 96, room)
            self.summary_tokens += add

    def _enforce(self) -> None:
        while self.live_kv_tokens > self.window_tokens and self.records:
            record = self._evict_oldest_tokens(self.live_kv_tokens - self.window_tokens, mark_lost=False)
            if record is not None:
                self._summarize_record(record)

    def metadata(self) -> dict[str, Any]:
        return {
            "window_tokens": self.window_tokens,
            "summary_budget_tokens": self.summary_budget_tokens,
            "summary_tokens": self.summary_tokens,
            "summary_facts": sorted(self.summary_facts),
        }


class CpuOffloadPolicy(KVPolicy):
    name = "cpu_offload_sim"
    description = "Keep a GPU window resident and simulate CPU KV offload for older tokens."

    def __init__(self, *, gpu_window_tokens: int = 8192, penalty_ms_per_1k_offloaded: float = 0.35) -> None:
        super().__init__()
        self.gpu_window_tokens = gpu_window_tokens
        self.penalty_ms_per_1k_offloaded = penalty_ms_per_1k_offloaded
        self.offloaded_tokens = 0
        self.offloaded_facts: set[str] = set()

    def _offload_oldest(self) -> Record | None:
        record = self._evict_oldest_tokens(self.active_tokens - self.gpu_window_tokens, mark_lost=False)
        if record is None:
            return None
        self.offloaded_tokens += record.tokens
        if record.fact_id:
            self.offloaded_facts.add(record.fact_id)
            self.retained_facts.discard(record.fact_id)
        return record

    def _enforce(self) -> None:
        while self.active_tokens > self.gpu_window_tokens and self.records:
            self._offload_oldest()

    def has_fact(self, fact_id: str | None) -> bool:
        return bool(fact_id and (fact_id in self.retained_facts or fact_id in self.offloaded_facts))

    @property
    def extra_latency_ms(self) -> float:
        return (self.offloaded_tokens / 1000.0) * self.penalty_ms_per_1k_offloaded

    def metadata(self) -> dict[str, Any]:
        return {
            "gpu_window_tokens": self.gpu_window_tokens,
            "offloaded_tokens": self.offloaded_tokens,
            "offloaded_facts": sorted(self.offloaded_facts),
            "penalty_ms_per_1k_offloaded": self.penalty_ms_per_1k_offloaded,
        }


class QuantizedKvPolicy(KVPolicy):
    name = "quantized_kv_sim"
    description = "Keep all KV resident but simulate lower-bit KV cache storage."

    def __init__(self, *, kv_byte_scale: float = 0.5) -> None:
        super().__init__()
        self.kv_byte_scale = kv_byte_scale

    def metadata(self) -> dict[str, Any]:
        return {"kv_byte_scale": self.kv_byte_scale}


class PrefixReusePolicy(KVPolicy):
    name = "prefix_reuse"
    description = "Simulate reuse of a repeated prefix without changing trace contents."

    def __init__(self, *, prefix_ratio: float = 0.25, max_reused_tokens: int = 2048) -> None:
        super().__init__()
        self.prefix_ratio = prefix_ratio
        self.max_reused_tokens = max_reused_tokens

    @property
    def live_kv_tokens(self) -> int:
        reused = min(self.max_reused_tokens, int(self.total_tokens_seen * self.prefix_ratio))
        return max(0, self.active_tokens - reused)

    def metadata(self) -> dict[str, Any]:
        return {"prefix_ratio": self.prefix_ratio, "max_reused_tokens": self.max_reused_tokens}


POLICY_DESCRIPTIONS = {
    cls.name: cls.description
    for cls in (
        FullGpuPolicy,
        TruncatePolicy,
        SlidingWindowPolicy,
        SummaryEvictPolicy,
        CpuOffloadPolicy,
        QuantizedKvPolicy,
        PrefixReusePolicy,
    )
}


def create_policy(name: str, *, window_tokens: int | None = None, summary_budget_tokens: int = 1024) -> KVPolicy:
    key = name.strip()
    if key == "full_gpu":
        return FullGpuPolicy()
    if key == "naive_truncate":
        return TruncatePolicy(window_tokens=window_tokens or 8192)
    if key == "sliding_window":
        return SlidingWindowPolicy(window_tokens=window_tokens or 16384)
    if key == "summary_evict":
        return SummaryEvictPolicy(window_tokens=window_tokens or 12288, summary_budget_tokens=summary_budget_tokens)
    if key == "cpu_offload_sim":
        return CpuOffloadPolicy(gpu_window_tokens=window_tokens or 8192)
    if key == "quantized_kv_sim":
        return QuantizedKvPolicy(kv_byte_scale=0.5)
    if key == "prefix_reuse":
        return PrefixReusePolicy()
    valid = ", ".join(sorted(POLICY_DESCRIPTIONS))
    raise KeyError(f"unknown policy {name!r}; valid policies: {valid}")
