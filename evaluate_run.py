"""Score a run_dt4d.py results folder against the DT4D ground truth.

  python evaluate_run.py --run results/bearVGG_Jump1 \
      --anime data/DT4D/animals/bearVGG_Jump1/bearVGG_Jump1.anime

Runs made by the current run_dt4d.py store the .anime path, normalisation and shared
sample points in run_meta.json / samples.npz, so --anime is only needed for older runs
or when the data has moved. Writes metrics.json and metrics.csv into the run folder.
"""
import argparse

import torch

from sfdt4d.metrics import evaluate_run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, nargs="+", help="one or more results folders")
    p.add_argument("--anime", default=None, help=".anime file (overrides run_meta.json)")
    p.add_argument("--up", choices=["y", "z"], default=None)
    p.add_argument("--ref", type=int, default=None, help="reference frame (older runs without run_meta.json)")
    p.add_argument("--seed", type=int, default=None, help="seed of the run (older runs without samples.npz)")
    p.add_argument("--mesh-res", type=int, default=100, help="superquadric mesh resolution for Chamfer")
    p.add_argument("--n-gt", type=int, default=100_000, help="surface samples for Chamfer / F-score")
    p.add_argument("--seal", type=int, default=0,
                   help="close gaps in open meshes before filling, for the IoU (Nyana's fix; 3 = her value, 0 = original)")
    p.add_argument("--tag", default="", help="write metrics_<tag>.json instead of metrics.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    for run in a.run:
        r = evaluate_run(run, a.anime, a.up, a.ref, a.seed, a.device, a.mesh_res, a.n_gt,
                         seal=a.seal, tag=a.tag)
        s = r["summary"]
        print(f"{run}: CD {s['chamfer_l1_mean']:.4f} (worst {s['chamfer_l1_worst']:.4f} @ "
              f"{s['chamfer_l1_worst_frame']})  F1 {s['f1_mean']:.3f}  IoU {s['iou_mean']:.3f}"
              + (f"  stability {s['label_stability_mean']:.3f}" if "label_stability_mean" in s else ""))


if __name__ == "__main__":
    main()
