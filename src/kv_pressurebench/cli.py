from __future__ import annotations

import argparse
import shlex
import sys
import time
from pathlib import Path
from typing import Iterable

from .doctor import collect_doctor_report
from .evidence import write_evidence_package
from .fixtures import available_traces
from .models import MODEL_SPECS, PRESETS
from .report import generate_report
from .simulate import DEFAULT_POLICIES, build_run_config, run_simulation


def _split_csv(value: str | None, default: Iterable[str]) -> tuple[str, ...]:
    if not value:
        return tuple(default)
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _command_string(argv: list[str] | None) -> str:
    if argv is None:
        argv = sys.argv[1:]
    return "kvpb " + " ".join(shlex.quote(item) for item in argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvpb",
        description="Replay deterministic agent-shaped traces under different KV residency policies.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="print environment and optional backend availability")
    doctor.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    run = sub.add_parser("run", help="run a simulator or optional live backend and write an evidence package")
    run.add_argument("--preset", default="rtx4060ti-smoke", choices=sorted(PRESETS), help="benchmark preset")
    run.add_argument("--backend", default="sim", choices=("sim", "torch_hf", "vllm"), help="execution backend")
    run.add_argument("--policies", default=",".join(DEFAULT_POLICIES), help="comma-separated policies for sim backend")
    run.add_argument("--traces", default="", help=f"comma-separated traces; valid: {', '.join(available_traces())}")
    run.add_argument("--trace-scale", choices=("tiny", "smoke"), default=None, help="override preset trace scale")
    run.add_argument("--model", default=None, help="built-in sim model key or Hugging Face model for live backend")
    run.add_argument("--seed", type=int, default=13, help="deterministic fixture seed")
    run.add_argument("--max-new-tokens", type=int, default=None, help="generation tokens for live probes")
    run.add_argument("--window-tokens", type=int, default=None, help="override eviction/offload window tokens")
    run.add_argument("--summary-budget-tokens", type=int, default=1024, help="summary_evict budget")
    run.add_argument("--max-events", type=int, default=None, help="debug limiter for events per trace")
    run.add_argument("--out", default="", help="output evidence directory")
    run.add_argument("--results-json", default="", help="optional compact JSON copy for results/")

    report = sub.add_parser("report", help="regenerate report.md and plots for an evidence package")
    report.add_argument("run_dir", help="artifacts/runs/<id> directory")

    fixtures = sub.add_parser("fixtures", help="list deterministic trace fixtures")
    fixtures.add_argument("--json", action="store_true")

    collect = sub.add_parser("collect", help="collect evidence packages into results/ summary files")
    collect.add_argument("--runs", nargs="+", required=True, help="evidence run directories to summarize")
    collect.add_argument("--results-dir", default="results", help="directory for summary.json and raw copies")
    collect.add_argument("--ablation-run", default="", help="run id or path to use for ablation.json")
    collect.add_argument("--benchmark-summary-json", default="", help="optional HotForge benchmark_summary.json path")
    collect.add_argument("--command", dest="commands_run", action="append", default=[], help="extra command to record")
    collect.add_argument("--unit-tests-status", default="", help="unit test status string for benchmark summary")
    collect.add_argument("--doctor-status", default="", help="doctor status string for benchmark summary")
    return parser


def _run(args: argparse.Namespace, argv: list[str] | None) -> int:
    policies = _split_csv(args.policies, DEFAULT_POLICIES)
    traces = _split_csv(args.traces, ())
    command = _command_string(argv)
    out = Path(args.out) if args.out else Path("artifacts") / "runs" / time.strftime("%Y%m%d-%H%M%S")
    max_new_tokens = args.max_new_tokens
    config = build_run_config(
        preset_name=args.preset,
        backend=args.backend,
        policies=policies,
        model_name=args.model if args.backend == "sim" else None,
        trace_scale=args.trace_scale,
        traces=traces or None,
        seed=args.seed,
        generation_tokens=max_new_tokens,
        window_tokens=args.window_tokens,
        summary_budget_tokens=args.summary_budget_tokens,
        max_events=args.max_events,
        command=command,
    )
    if args.backend == "sim":
        result = run_simulation(config)
    elif args.backend == "torch_hf":
        from .backends.torch_hf import run_torch_hf

        live_model = args.model or "hf-internal-testing/tiny-random-GPT2LMHeadModel"
        result = run_torch_hf(config, model_name=live_model, max_new_tokens=max_new_tokens or config.generation_tokens)
    elif args.backend == "vllm":
        from .backends.vllm_backend import run_vllm_probe

        result = run_vllm_probe(config, model_name=args.model)
    else:  # pragma: no cover
        raise AssertionError(args.backend)

    evidence_dir = write_evidence_package(
        out,
        run_result=result,
        backend=args.backend,
        preset=args.preset,
        command=command,
        results_json=args.results_json or None,
    )
    print(f"wrote evidence package: {evidence_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        report = collect_doctor_report()
        if args.json:
            print(report.to_json())
        else:
            print(report.to_json())
        return 0
    if args.command == "fixtures":
        traces = available_traces()
        if args.json:
            import json

            print(json.dumps({"fixtures": traces}, indent=2))
        else:
            for name in traces:
                print(name)
        return 0
    if args.command == "collect":
        from .collect import collect_results_package

        collect_results_package(
            args.runs,
            results_dir=args.results_dir,
            ablation_run=args.ablation_run or None,
            benchmark_summary_json=args.benchmark_summary_json or None,
            extra_commands=args.commands_run,
            unit_tests_status=args.unit_tests_status,
            doctor_status=args.doctor_status,
        )
        print(f"wrote collected results: {args.results_dir}")
        return 0
    if args.command == "run":
        return _run(args, argv)
    if args.command == "report":
        report_path = generate_report(args.run_dir)
        print(f"wrote report: {report_path}")
        return 0
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
