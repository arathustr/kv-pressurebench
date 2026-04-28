# Evidence Package

Run ID: `pressure-boundary`

Thesis: Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

Backend: `sim`
Preset: `rtx4060ti-pressure`
Command: `kvpb run --preset rtx4060ti-pressure --backend sim --window-tokens 2048 --out 'artifacts\runs\pressure-boundary' --results-json 'results\pressure_boundary.json'`
Metrics parquet: `skipped: pandas not installed`

Open `report.md` for the generated policy table and plots.
