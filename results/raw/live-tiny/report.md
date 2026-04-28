# KV PressureBench Evidence Report

Run: `live-tiny`

Thesis: Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

## Reproducibility

- Command: `kvpb run --preset rtx4060ti-live --backend torch_hf --model hf-internal-testing/tiny-random-GPT2LMHeadModel --max-new-tokens 8 --out 'artifacts\runs\live-tiny' --results-json 'results\live_tiny.json'`
- Backend: `torch_hf`
- Preset: `rtx4060ti-live`
- Wall time: `0.000s`

## Policy Summary

| policy | trace | status | peak KV GiB | max TPOT ms | retrieval | fail reason |
| --- | --- | --- | ---: | ---: | ---: | --- |
| full_gpu | code-repair-loop | failed | 0.000 | 0.00 | n/a | torch or transformers is not importable |

## Limitations

# Limitations

- Simulator metrics are predictions from explicit KV accounting and latency assumptions; they are not hardware measurements.
- Live GPU measurements, when present, are limited to the local model, driver, PyTorch/Transformers version, and generation length recorded in env.json and manifest.json.
- Synthetic traces preserve token shapes and planted retrieval probes, but they do not claim to reproduce semantic difficulty of real agent tasks.
- vLLM and TensorRT-LLM comparisons are optional because support depends on platform, CUDA build, and backend feature availability.
- README-level claims must cite generated files under artifacts/runs/ or results/; ungenerated benchmark numbers are intentionally absent.
- Backend `torch_hf` may fail before measurement; the failure log is still evidence and should not be hidden.
