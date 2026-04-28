from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kv_pressurebench.cli import main
from kv_pressurebench.collect import collect_results_package
from kv_pressurebench.evidence import write_evidence_package
from kv_pressurebench.simulate import build_run_config, run_simulation


class EvidenceAndCliTest(unittest.TestCase):
    def test_evidence_schema_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            config = build_run_config(
                preset_name="tiny-ci",
                backend="sim",
                policies=("full_gpu", "naive_truncate"),
                command="unit-test",
            )
            result = run_simulation(config)
            write_evidence_package(out, run_result=result, backend="sim", preset="tiny-ci", command="unit-test")
            for name in (
                "manifest.json",
                "env.json",
                "metrics.jsonl",
                "summary.json",
                "cost_time.json",
                "trace_events.jsonl",
                "limitations.md",
                "report.md",
            ):
                self.assertTrue((out / name).exists(), name)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], "kvpb.evidence.v1")
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["totals"]["episodes"], 2)

    def test_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cli-run"
            results = Path(tmp) / "dry.json"
            code = main(
                [
                    "run",
                    "--preset",
                    "tiny-ci",
                    "--backend",
                    "sim",
                    "--policies",
                    "full_gpu,summary_evict",
                    "--out",
                    str(out),
                    "--results-json",
                    str(results),
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue((out / "manifest.json").exists())
            self.assertTrue(results.exists())

    def test_collect_results_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "pressure-boundary"
            config = build_run_config(
                preset_name="tiny-ci",
                backend="sim",
                policies=("full_gpu", "summary_evict"),
                command="unit-test collect",
            )
            result = run_simulation(config)
            write_evidence_package(
                run_dir,
                run_result=result,
                backend="sim",
                preset="tiny-ci",
                command="unit-test collect",
            )
            results_dir = root / "results"
            benchmark_summary = root / "benchmark_summary.json"
            collect_results_package(
                [run_dir],
                results_dir=results_dir,
                ablation_run=str(run_dir),
                benchmark_summary_json=benchmark_summary,
                unit_tests_status="passed: unit test",
            )
            for name in ("summary.json", "ablation.json", "environment.json"):
                self.assertTrue((results_dir / name).exists(), name)
            self.assertTrue((results_dir / "raw" / "pressure-boundary" / "metrics.jsonl").exists())
            self.assertTrue(benchmark_summary.exists())
            ablation = json.loads((results_dir / "ablation.json").read_text(encoding="utf-8"))
            self.assertEqual(ablation["control_variable"], "KV residency policy")
            summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["key_results"]["source_run_count"], 1)


if __name__ == "__main__":
    unittest.main()
