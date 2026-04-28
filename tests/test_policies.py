from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kv_pressurebench.fixtures import TraceEvent
from kv_pressurebench.policies import CpuOffloadPolicy, FullGpuPolicy, SummaryEvictPolicy, TruncatePolicy


def event(index: int, kind: str, tokens: int, fact_id: str | None = None) -> TraceEvent:
    return TraceEvent(
        event_id=f"e{index}",
        trace_name="unit",
        index=index,
        kind=kind,
        tokens=tokens,
        fact_id=fact_id,
        content_hash=f"h{index}",
    )


class PolicyTest(unittest.TestCase):
    def test_full_gpu_keeps_fact(self) -> None:
        policy = FullGpuPolicy()
        policy.observe(event(0, "fact", 10, "f0"))
        policy.observe(event(1, "tool", 1000))
        self.assertTrue(policy.has_fact("f0"))
        self.assertEqual(policy.snapshot().live_kv_tokens, 1010)

    def test_naive_truncate_loses_old_fact(self) -> None:
        policy = TruncatePolicy(window_tokens=100)
        policy.observe(event(0, "fact", 10, "f0"))
        policy.observe(event(1, "tool", 150))
        self.assertFalse(policy.has_fact("f0"))
        self.assertLessEqual(policy.snapshot().live_kv_tokens, 100)

    def test_summary_evict_preserves_fact_with_budget(self) -> None:
        policy = SummaryEvictPolicy(window_tokens=100, summary_budget_tokens=32)
        policy.observe(event(0, "fact", 10, "f0"))
        policy.observe(event(1, "tool", 150))
        self.assertTrue(policy.has_fact("f0"))
        self.assertLessEqual(policy.snapshot().live_kv_tokens, 100)

    def test_truncate_retains_tail_of_oversized_event(self) -> None:
        policy = TruncatePolicy(window_tokens=100)
        policy.observe(event(0, "tool", 250))
        snapshot = policy.snapshot()
        self.assertEqual(snapshot.live_kv_tokens, 100)

    def test_offload_moves_only_excess_tokens(self) -> None:
        policy = CpuOffloadPolicy(gpu_window_tokens=100)
        policy.observe(event(0, "tool", 250))
        snapshot = policy.snapshot()
        self.assertEqual(snapshot.live_kv_tokens, 100)
        self.assertEqual(snapshot.metadata["offloaded_tokens"], 150)


if __name__ == "__main__":
    unittest.main()
