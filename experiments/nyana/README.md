# Nyana's methods (vendored, unchanged)

Copied without changes from Nyana Wright's repo (`Nyana-Wright/4d-animation`, commit `c09b8fc` plus the then-uncommitted `temporal_optimization.py`), so they can be run and scored alongside ours with `evaluate_run.py`.

| file | what it is |
|---|---|
| `consistent_experiment.py` | frame-by-frame driver built on Edward's pipeline. `--mode none/soft/hard/rigid` sets what may change after frame 0, and `--reference-from <run>` fixes size/roundness to each primitive's average over that run (`avgref`) |
| `consistent_sq.py` | identical to Edward's `sfdt4d/consistent.py` (before our `run_stage` fix) |
| `dt4d_data.py` | Edward's `sfdt4d/dt4d.py`, plus a "sealed" `volume_points` that closes gaps in open DT4D meshes before filling |
| `temporal_optimization.py` | joint fit over all frames: shared size, roundness and taper; per-frame pose and bending; acceleration smoothness on pose and bending |

Run from a working folder, because outputs go to `outputs/<sequence>/<run>` relative to it:

```bash
cd ~/results/nyana
python ~/superflex/experiments/nyana/consistent_experiment.py --mode none --anime <file.anime> --checkpoint-folder ~/superflex/checkpoints/superflex
python ~/superflex/experiments/nyana/temporal_optimization.py --anime <file.anime> --out joint/<sequence> --ckpt-dir ~/superflex/checkpoints/superflex
```
