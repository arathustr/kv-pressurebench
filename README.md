# KV PressureBench

**Thesis:** Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

KV PressureBench replays fixed agent-shaped traces and changes one control variable: **KV residency policy**. The pressure-boundary result below is generated from `results/ablation.json`, collected from `artifacts/runs/pressure-boundary` with `window_tokens=2048`; these are simulator predictions, not live serving throughput.

| policy | role | completed / episodes | failed | peak KV GiB | max TPOT ms | retrieval accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `full_gpu` | baseline | 0 / 4 | 4 | 0.641250 | 50.769250 | n/a |
| `summary_evict` | ablation | 4 / 4 | 0 | 0.270000 | 12.573440 | 1.000 |
| `cpu_offload_sim` | ablation | 4 / 4 | 0 | 0.270000 | 23.545240 | 1.000 |
| `naive_truncate` | ablation | 4 / 4 | 0 | 0.270000 | 12.573440 | 0.000 |
| `sliding_window` | ablation | 4 / 4 | 0 | 0.270000 | 12.573440 | 0.000 |
| `quantized_kv_sim` | ablation | 0 / 4 | 4 | 0.562148 | 29.435315 | n/a |

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\kvpb.exe doctor
.\.venv\Scripts\kvpb.exe run --preset tiny-ci --backend sim --out artifacts\runs\dry-smoke --results-json results\dry_smoke.json
.\.venv\Scripts\kvpb.exe report artifacts\runs\dry-smoke
```

## Why this exists

Agent harnesses keep appending tool outputs, logs, code diffs, browser text, and retrieval snippets. On a 16GB local GPU, that growing trace can make live KV cache dominate VRAM and per-token latency before task quality is the limiting factor. The failure mode is not "the model got worse"; it is scheduler pressure from a state representation that keeps expanding.

The project is scoped for local reproduction on CPU plus a single RTX 4060 Ti-class GPU. The default evidence path avoids multi-card training, H100-only benchmarks, external leaderboards, and prompt-only comparisons.

## Core idea

The benchmark keeps trace shape, model KV accounting, hardware memory budget, batch size, generation length, and seed fixed. It then swaps only the KV residency policy:

- `full_gpu`: keep every token's KV cache resident on GPU.
- `naive_truncate`: keep only the most recent active tokens.
- `summary_evict`: evict old payload tokens into a bounded synthetic summary budget.
- `sliding_window`: bound live KV with a larger sliding attention window.
- `cpu_offload_sim`: keep a GPU window resident and simulate CPU KV offload for older tokens.
- `quantized_kv_sim`: keep all KV resident but simulate lower-bit KV cache storage.

The measurements are intentionally boring: predicted KV VRAM, predicted TPOT under KV pressure, OOM or stall outcomes, retrieval-probe accuracy for planted early/middle/late facts, completed episodes, and local cost/time records.

## What changed

The control variable is the KV residency policy. The committed evidence package changes that variable across six policies while holding the trace fixture, trace scale, model KV accounting spec, hardware memory budget, batch size, generation token count, and seed fixed, as recorded in `results/ablation.json`.

This makes the main comparison an engineering intervention rather than a prompt, temperature, or model swap. The benchmark asks which residency policy preserves long-trace facts while staying inside a local memory budget.

## Benchmark

Source files:

- `results/summary.json`: collected benchmark table, key results, source runs, and local cost/time records.
- `results/ablation.json`: pressure-boundary baseline and ablations for the KV residency control variable.
- `results/environment.json`: local doctor output plus per-run environment records.
- `results/raw/`: copied raw evidence files for each collected run.

Recorded runs from `results/summary.json`:

| run | backend | completed / episodes | failed | tokens processed | wall time s | note |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `dry-smoke` | `sim` | 6 / 6 | 0 | 31,560 | 0.000876 | schema and CI smoke |
| `smoke` | `sim` | 24 / 24 | 0 | 670,062 | 0.009414 | RTX 4060 Ti-sized simulator run |
| `pressure-boundary` | `sim` | 16 / 24 | 8 | 496,138 | 0.008308 | main ablation source |
| `live-tiny` | `torch_hf` | 0 / 1 | 1 | 0 | 0.000000 | recorded backend-unavailable failure |

Each generated run directory contains `manifest.json`, `env.json`, `trace_events.jsonl`, raw metrics, `summary.json`, `cost_time.json`, `report.md`, dependency-free SVG plots where applicable, and `limitations.md`. No README benchmark number should be trusted unless it can be traced back to those files.

## Ablation

The main ablation is `results/ablation.json`, sourced from `artifacts/runs/pressure-boundary`. The baseline is `full_gpu`; every other row is a policy ablation over the same trace and accounting setup.

| policy | delta completed vs `full_gpu` | delta failed vs `full_gpu` | delta peak KV GiB | delta max TPOT ms | interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| `summary_evict` | +4 | -4 | -0.371250 | -38.195810 | preserves planted facts while staying inside the window |
| `cpu_offload_sim` | +4 | -4 | -0.371250 | -27.224010 | preserves facts but pays offload latency |
| `naive_truncate` | +4 | -4 | -0.371250 | -38.195810 | avoids failure but loses early facts |
| `sliding_window` | +4 | -4 | -0.371250 | -38.195810 | avoids failure but loses early facts |
| `quantized_kv_sim` | 0 | 0 | -0.079102 | -21.333935 | reduces bytes but still fails this pressure case |

The retrieval result is the taste test: policies can look successful on completion and TPOT while deleting the facts an agent later needs. In this evidence package, `summary_evict` and `cpu_offload_sim` finish all pressure-boundary episodes with retrieval accuracy `1.000`; `naive_truncate` and `sliding_window` also finish but record `0.000`.

## Reproduce

The simulator path uses only the Python standard library after editable install and is suitable for CPU-only CI. The commands below reproduce the committed evidence layout on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m unittest discover -s tests
.\.venv\Scripts\python benchmarks\run_smoke.py --out artifacts\runs\dry-smoke --results-json results\dry_smoke.json
.\.venv\Scripts\python benchmarks\run_smoke.py --preset rtx4060ti-smoke --out artifacts\runs\smoke --results-json results\rtx4060ti_smoke.json
.\.venv\Scripts\python -m kv_pressurebench run --preset rtx4060ti-pressure --backend sim --window-tokens 2048 --out artifacts\runs\pressure-boundary --results-json results\pressure_boundary.json
.\.venv\Scripts\python -m kv_pressurebench run --preset rtx4060ti-live --backend torch_hf --model hf-internal-testing/tiny-random-GPT2LMHeadModel --max-new-tokens 8 --out artifacts\runs\live-tiny --results-json results\live_tiny.json
.\.venv\Scripts\python -m kv_pressurebench collect --runs artifacts\runs\dry-smoke artifacts\runs\smoke artifacts\runs\pressure-boundary artifacts\runs\live-tiny --results-dir results --ablation-run pressure-boundary
```

On Linux or macOS, use the same module commands with forward slashes and the virtualenv Python at `.venv/bin/python`.

The committed `live-tiny` evidence is a failure record from an environment where `torch` or `transformers` was not importable. Install the optional live dependencies only when you want to replace that record with a real Transformers smoke measurement.

## Failure cases / limitations

- Simulator latency is a prediction from explicit assumptions, not a substitute for measured live backend throughput.
- The live `torch_hf` smoke run is recorded as backend-unavailable in this evidence package; it is not a throughput comparison.
- Synthetic traces preserve token shapes and retrieval-probe positions but do not claim to model semantic task difficulty.
- Built-in model specs are KV-accounting approximations unless replaced by exact live config reads.
- vLLM and TensorRT-LLM comparisons are optional future probes, not part of the committed benchmark evidence.
- 7B quantized and larger runs may fit some 16GB systems, but they are not part of the default reproducible path.

## Citation / credits

If you use this repository or its generated evidence package, cite `CITATION.cff`.

```yaml
title: "KV PressureBench"
version: "0.1.0"
date-released: "2026-04-29"
authors:
  - name: "KV PressureBench contributors"
license: "MIT"
```

KV PressureBench is released under the MIT license. The deterministic trace fixtures, simulator, CLI, evidence collector, and documentation live in this repository so the benchmark can be regenerated instead of copied as a static table.
