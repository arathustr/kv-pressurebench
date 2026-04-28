from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kv_pressurebench.fixtures import available_traces, generate_fixture


class FixtureTest(unittest.TestCase):
    def test_fixture_determinism(self) -> None:
        first = generate_fixture("code-repair-loop", seed=7, scale="tiny")
        second = generate_fixture("code-repair-loop", seed=7, scale="tiny")
        self.assertEqual(first.stable_json(), second.stable_json())

    def test_fixture_seed_changes_shape(self) -> None:
        first = generate_fixture("code-repair-loop", seed=7, scale="tiny")
        second = generate_fixture("code-repair-loop", seed=8, scale="tiny")
        self.assertNotEqual(first.stable_json(), second.stable_json())

    def test_all_fixtures_have_three_facts_and_probes(self) -> None:
        for name in available_traces():
            fixture = generate_fixture(name, scale="tiny")
            self.assertEqual(len(fixture.facts), 3)
            self.assertGreaterEqual(sum(1 for event in fixture.events if event.kind == "probe"), 3)


if __name__ == "__main__":
    unittest.main()

