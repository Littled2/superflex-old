# Bear viewer and report

Browser viewer (two runs side by side, synced camera and frame) and the report builder for the bear regularisation experiments.

1. On the server, pack the runs: `PYTHONPATH=. python experiments/pack_viewer.py --root ~/results/exp --anime <bear.anime> --out ~/viewer_data --res 18`
2. Get the summaries: the `final.sh` snippet in the session notes, or any script that writes each run's `metrics.json` summary into one JSON file keyed by run name.
3. Build:
   - viewer only: `python build_report.py results.json template.html <viewer_data>/viewer.html viewer`
   - full report: `python build_report.py results.json template.html <viewer_data>/report.html`
4. Serve the folder (e.g. `python -m http.server` inside it) and open the page. It loads `meta.json`, `mesh.b64.txt` and `run_*.b64.txt` from the same folder.

The report text in `build_report.py` is written for the bearVGG_Jump1 results of 24 Nov 2026. Update the findings if you re-run.
