# KV PressureBench Evidence Report

Run: `dry-smoke`

Thesis: Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

## Reproducibility

- Command: `kvpb run --preset tiny-ci --backend sim --out 'artifacts\runs\dry-smoke' --results-json 'results\dry_smoke.json'`
- Backend: `sim`
- Preset: `tiny-ci`
- Wall time: `0.001s`

## Policy Summary

| policy | trace | status | peak KV GiB | max TPOT ms | retrieval | fail reason |
| --- | --- | --- | ---: | ---: | ---: | --- |
| full_gpu | code-repair-loop | completed | 0.130 | 4.42 | 1.000 |  |
| naive_truncate | code-repair-loop | completed | 0.130 | 4.42 | 1.000 |  |
| summary_evict | code-repair-loop | completed | 0.130 | 4.42 | 1.000 |  |
| sliding_window | code-repair-loop | completed | 0.130 | 4.42 | 1.000 |  |
| cpu_offload_sim | code-repair-loop | completed | 0.130 | 4.42 | 1.000 |  |
| quantized_kv_sim | code-repair-loop | completed | 0.065 | 4.42 | 1.000 |  |

## Plots

- [kv_bytes_over_time.svg](plots/kv_bytes_over_time.svg)
- [tpot_over_time.svg](plots/tpot_over_time.svg)

## Limitations

# Limitations

- Simulator metrics are predictions from explicit KV accounting and latency assumptions; they are not hardware measurements.
- Live GPU measurements, when present, are limited to the local model, driver, PyTorch/Transformers version, and generation length recorded in env.json and manifest.json.
- Synthetic traces preserve token shapes and planted retrieval probes, but they do not claim to reproduce semantic difficulty of real agent tasks.
- vLLM and TensorRT-LLM comparisons are optional because support depends on platform, CUDA build, and backend feature availability.
- README-level claims must cite generated files under artifacts/runs/ or results/; ungenerated benchmark numbers are intentionally absent.
