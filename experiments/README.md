# Regularisation experiments

This folder holds the experiment series from the 17 Nov 2026 supervisor meeting. It covers held-out evaluation against DT4D ground truth, constraints on the deformation parameters, and soft regularisers. Everything runs on **bearVGG_Jump1**.

| file | what it does |
|---|---|
| `grid.yaml` | the named runs (E0–E5), each one a set of `run_dt4d.py` flags |
| `run_grid.py` | runs selected groups into `results/exp/<name>/`; skips runs that already have `metrics.json` |
| `summarise.py` | `summary.md`, `summary.csv` and per-frame plots across runs |
| `colab_setup.ipynb` | installs everything on a Colab GPU and runs the grid, writing results to Drive |
| `../evaluate_run.py` | scores any results folder, including older ones, against the ground truth |

## Metrics (`sfdt4d/metrics.py`)

All distances are in X's normalised units. X's surface fits in roughly [-0.5, 0.5]³.

* **Fit (primary).**
  * Chamfer-L1 and F-score at 1% and 2%, comparing the primitive mesh with 100k *fresh* GT surface samples. These are not the 4096 points that were fitted.
  * Sharp IoU on fresh volume points.
* **Consistency.**
  * `label_stability`: the share of the shared surface points that are still nearest to the primitive that owned them on X.
  * `own_residual`: how far points are from their own primitive.
* **Motion.** `jitter_trans` and `jitter_rot_deg` measure how far each primitive's frame-to-frame motion is from the rigid motion of its own points.
* **Deformation.** `|taper|`, `|bend|`, and their second difference over time (`*_accel`).

## New `run_dt4d.py` flags

| flag | values | effect (frames after X unless stated) |
|---|---|---|
| `--taper` | `on` / `off` / `freeze-x` | `off` also applies to X |
| `--bend` | `full` / `single` / `off` / `freeze-x` | `single`: only the channel along each primitive's longest axis is optimised; `off` also applies to X |
| `--w-pose-anchor` | float, default 0 | keeps the pose near its Procrustes-transferred value |
| `--w-deform-temporal` | float, default 0 | keeps taper/bend near the previous frame's fit |
| `--w-deform-x` | float, default 0 | keeps taper/bend near X's fit |
| `--preset initial` | | baseline: no Procrustes, no label loss, free intrinsics |
| `--independent` | | baseline: network and refinement on every frame separately |
| `--eval` | | runs the metrics when the run finishes |

With no new flags, `run_dt4d.py` behaves exactly as before.

## Order

1. Run E0 and time it.
2. Run E1 and E2. Set `bases.best_e2` in `grid.yaml`.
3. Run E3. Set `bases.best_e3`, and add the leave-one-out runs to E4.
4. Run E4 and E5.

A config "wins" if it improves consistency (stability, jitter) without worsening mean Chamfer by more than 5%, or if it improves both.
