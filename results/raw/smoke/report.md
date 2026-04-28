# KV PressureBench Evidence Report

Run: `smoke`

Thesis: Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

## Reproducibility

- Command: `kvpb run --preset rtx4060ti-smoke --backend sim --out 'artifacts\runs\smoke' --results-json 'results\rtx4060ti_smoke.json'`
- Backend: `sim`
- Preset: `rtx4060ti-smoke`
- Wall time: `0.009s`

## Policy Summary

| policy | trace | status | peak KV GiB | max TPOT ms | retrieval | fail reason |
| --- | --- | --- | ---: | ---: | ---: | --- |
| full_gpu | code-repair-loop | completed | 0.606 | 11.78 | 1.000 |  |
| full_gpu | browser-tool-loop | completed | 0.719 | 12.49 | 1.000 |  |
| full_gpu | retrieval-heavy-loop | completed | 0.963 | 14.01 | 1.000 |  |
| full_gpu | log-analysis-loop | completed | 0.933 | 13.82 | 1.000 |  |
| naive_truncate | code-repair-loop | completed | 0.236 | 9.47 | 1.000 |  |
| naive_truncate | browser-tool-loop | completed | 0.236 | 9.47 | 1.000 |  |
| naive_truncate | retrieval-heavy-loop | completed | 0.236 | 9.47 | 1.000 |  |
| naive_truncate | log-analysis-loop | completed | 0.236 | 9.47 | 0.667 |  |
| summary_evict | code-repair-loop | completed | 0.354 | 10.21 | 1.000 |  |
| summary_evict | browser-tool-loop | completed | 0.354 | 10.21 | 1.000 |  |
| summary_evict | retrieval-heavy-loop | completed | 0.354 | 10.21 | 1.000 |  |
| summary_evict | log-analysis-loop | completed | 0.354 | 10.21 | 1.000 |  |
| sliding_window | code-repair-loop | completed | 0.473 | 10.95 | 1.000 |  |
| sliding_window | browser-tool-loop | completed | 0.473 | 10.95 | 1.000 |  |
| sliding_window | retrieval-heavy-loop | completed | 0.473 | 10.95 | 1.000 |  |
| sliding_window | log-analysis-loop | completed | 0.473 | 10.95 | 1.000 |  |
| cpu_offload_sim | code-repair-loop | completed | 0.236 | 13.96 | 1.000 |  |
| cpu_offload_sim | browser-tool-loop | completed | 0.236 | 15.33 | 1.000 |  |
| cpu_offload_sim | retrieval-heavy-loop | completed | 0.236 | 18.30 | 1.000 |  |
| cpu_offload_sim | log-analysis-loop | completed | 0.236 | 17.93 | 1.000 |  |
| quantized_kv_sim | code-repair-loop | completed | 0.303 | 11.78 | 1.000 |  |
| quantized_kv_sim | browser-tool-loop | completed | 0.360 | 12.49 | 1.000 |  |
| quantized_kv_sim | retrieval-heavy-loop | completed | 0.482 | 14.01 | 1.000 |  |
| quantized_kv_sim | log-analysis-loop | completed | 0.467 | 13.82 | 1.000 |  |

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
