from __future__ import annotations

from pathlib import Path

from kv_pressurebench.evidence import write_evidence_package
from kv_pressurebench.simulate import build_run_config, run_simulation


def main() -> None:
    config = build_run_config(
        preset_name="tiny-ci",
        backend="sim",
        policies=("full_gpu", "naive_truncate", "summary_evict"),
        command="python examples/minimal_sim.py",
    )
    result = run_simulation(config)
    out = write_evidence_package(
        Path("artifacts") / "runs" / "example-minimal",
        run_result=result,
        backend="sim",
        preset="tiny-ci",
        command="python examples/minimal_sim.py",
    )
    print(out)


if __name__ == "__main__":
    main()

