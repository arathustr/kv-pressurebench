# KV PressureBench Evidence Report

Run: `pressure-boundary`

Thesis: Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

## Reproducibility

- Command: `kvpb run --preset rtx4060ti-pressure --backend sim --window-tokens 2048 --out 'artifacts\runs\pressure-boundary' --results-json 'results\pressure_boundary.json'`
- Backend: `sim`
- Preset: `rtx4060ti-pressure`
- Wall time: `0.008s`

## Policy Summary

| policy | trace | status | peak KV GiB | max TPOT ms | retrieval | fail reason |
| --- | --- | --- | ---: | ---: | ---: | --- |
| full_gpu | code-repair-loop | failed | 0.557 | 27.09 | n/a | predicted KV bytes 597939979 exceed available budget 536870912 after 4220 trace tokens |
| full_gpu | browser-tool-loop | failed | 0.641 | 50.77 | n/a | predicted KV bytes 688536945 exceed available budget 536870912 after 4850 trace tokens |
| full_gpu | retrieval-heavy-loop | failed | 0.557 | 27.09 | n/a | predicted KV bytes 597939979 exceed available budget 536870912 after 4209 trace tokens |
| full_gpu | log-analysis-loop | failed | 0.551 | 25.78 | n/a | predicted KV bytes 591145206 exceed available budget 536870912 after 4166 trace tokens |
| naive_truncate | code-repair-loop | completed | 0.270 | 12.57 | 0.000 |  |
| naive_truncate | browser-tool-loop | completed | 0.270 | 12.57 | 0.000 |  |
| naive_truncate | retrieval-heavy-loop | completed | 0.270 | 12.57 | 0.000 |  |
| naive_truncate | log-analysis-loop | completed | 0.270 | 12.57 | 0.000 |  |
| summary_evict | code-repair-loop | completed | 0.270 | 12.57 | 1.000 |  |
| summary_evict | browser-tool-loop | completed | 0.270 | 12.57 | 1.000 |  |
| summary_evict | retrieval-heavy-loop | completed | 0.270 | 12.57 | 1.000 |  |
| summary_evict | log-analysis-loop | completed | 0.270 | 12.57 | 1.000 |  |
| sliding_window | code-repair-loop | completed | 0.270 | 12.57 | 0.000 |  |
| sliding_window | browser-tool-loop | completed | 0.270 | 12.57 | 0.000 |  |
| sliding_window | retrieval-heavy-loop | completed | 0.270 | 12.57 | 0.000 |  |
| sliding_window | log-analysis-loop | completed | 0.270 | 12.57 | 0.000 |  |
| cpu_offload_sim | code-repair-loop | completed | 0.270 | 19.21 | 1.000 |  |
| cpu_offload_sim | browser-tool-loop | completed | 0.270 | 20.58 | 1.000 |  |
| cpu_offload_sim | retrieval-heavy-loop | completed | 0.270 | 23.55 | 1.000 |  |
| cpu_offload_sim | log-analysis-loop | completed | 0.270 | 23.18 | 1.000 |  |
| quantized_kv_sim | code-repair-loop | failed | 0.562 | 29.44 | n/a | predicted KV bytes 603602289 exceed available budget 536870912 after 8527 trace tokens |
| quantized_kv_sim | browser-tool-loop | failed | 0.504 | 19.15 | n/a | predicted KV bytes 541316875 exceed available budget 536870912 after 7640 trace tokens |
| quantized_kv_sim | retrieval-heavy-loop | failed | 0.509 | 19.86 | n/a | predicted KV bytes 546979185 exceed available budget 536870912 after 7713 trace tokens |
| quantized_kv_sim | log-analysis-loop | failed | 0.535 | 23.90 | n/a | predicted KV bytes 574158275 exceed available budget 536870912 after 8105 trace tokens |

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
