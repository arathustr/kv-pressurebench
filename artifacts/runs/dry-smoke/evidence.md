# Evidence Package

Run ID: `dry-smoke`

Thesis: Long-running local agents collapse because their tool traces turn KV residency into the bottleneck before model reasoning quality becomes the limiting factor.

Backend: `sim`
Preset: `tiny-ci`
Command: `kvpb run --preset tiny-ci --backend sim --out 'artifacts\runs\dry-smoke' --results-json 'results\dry_smoke.json'`
Metrics parquet: `skipped: pandas not installed`

Open `report.md` for the generated policy table and plots.
