# Evidence Package

Run ID: `smoke`

Thesis: Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

Backend: `sim`
Preset: `rtx4060ti-smoke`
Command: `kvpb run --preset rtx4060ti-smoke --backend sim --out 'artifacts\runs\smoke' --results-json 'results\rtx4060ti_smoke.json'`
Metrics parquet: `skipped: pandas not installed`

Open `report.md` for the generated policy table and plots.
