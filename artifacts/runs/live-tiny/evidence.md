# Evidence Package

Run ID: `live-tiny`

Thesis: Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

Backend: `torch_hf`
Preset: `rtx4060ti-live`
Command: `kvpb run --preset rtx4060ti-live --backend torch_hf --model hf-internal-testing/tiny-random-GPT2LMHeadModel --max-new-tokens 8 --out 'artifacts\runs\live-tiny' --results-json 'results\live_tiny.json'`
Metrics parquet: `skipped: pandas not installed`

Open `report.md` for the generated policy table and plots.
