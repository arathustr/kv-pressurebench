from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kv_pressurebench.accounting import kv_bytes_for_tokens, kv_capacity_tokens, round_up_to_block
from kv_pressurebench.models import HardwareSpec, ModelSpec


class AccountingTest(unittest.TestCase):
    def test_round_up_to_block(self) -> None:
        self.assertEqual(round_up_to_block(0, 16), 0)
        self.assertEqual(round_up_to_block(1, 16), 16)
        self.assertEqual(round_up_to_block(32, 16), 32)

    def test_kv_bytes_formula(self) -> None:
        model = ModelSpec(
            name="unit",
            layers=2,
            attention_heads=4,
            kv_heads=2,
            head_dim=8,
            dtype_bytes=2,
        )
        self.assertEqual(model.kv_bytes_per_token, 128)
        self.assertEqual(kv_bytes_for_tokens(17, model, block_size=16, paging_overhead=1.0), 32 * 128)

    def test_capacity_is_block_aligned(self) -> None:
        model = ModelSpec(name="unit", layers=1, attention_heads=1, kv_heads=1, head_dim=1, dtype_bytes=1)
        hardware = HardwareSpec(name="unit-gpu", gpu_memory_gb=1 / 1024, reserve_gb=0)
        capacity = kv_capacity_tokens(model, hardware, block_size=16)
        self.assertEqual(capacity % 16, 0)
        self.assertGreater(capacity, 0)

    def test_capacity_does_not_drop_exact_block(self) -> None:
        model = ModelSpec(name="unit", layers=1, attention_heads=1, kv_heads=1, head_dim=1, dtype_bytes=1)
        hardware = HardwareSpec(name="unit-gpu", gpu_memory_gb=(32 * 2) / (1024**3), reserve_gb=0)
        self.assertEqual(kv_capacity_tokens(model, hardware, block_size=16), 32)


if __name__ == "__main__":
    unittest.main()
