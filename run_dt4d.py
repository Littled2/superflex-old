"""Fit one set of SuperFlex superquadrics to a DeformingThings4D sequence.

The reference frame X is decomposed by the network and refined. Every other
frame reuses X's primitives (same slots, same count, shared scale/exponents),
moved onto that frame by per-primitive Procrustes and then refined.
Frames are visited in order, each starting from the previous result, so a
large total deformation is split into small steps.

Example:
  python run_dt4d.py --anime data/DT4D/animals/bear3EP_Agression/bear3EP_Agression.anime \
      --target 60 --stride 5 --out results/bear_agression
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import trimesh

from sfdt4d.dt4d import read_anime, sample_shared_surface, volume_points, normalization_from
from sfdt4d.consistent import (ConsistentSQOptimization, PredictionHandler, load_model, predict,
                               single_handler, run_stage, evaluate, surface_labels,
                               transfer_by_procrustes, POSE, DEFORM, INTRINSIC)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--anime", required=True, help="path to a .anime file")
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default="checkpoints/superflex", help="folder with ckpt.pt + config.yaml")
    p.add_argument("--init-npz", default=None,
                   help="skip the network: start X from item 0 of this PredictionHandler .npz")
    p.add_argument("--ref", type=int, default=0, help="reference frame X")
    p.add_argument("--target", type=int, default=-1, help="last frame to fit (-1 = last)")
    p.add_argument("--stride", type=int, default=1, help="frame step between fits")
    p.add_argument("--frames", default=None,
                   help="explicit comma list, fitted in this order (overrides --target/--stride)")
    p.add_argument("--up", choices=["y", "z"], default="y", help="up axis of the .anime data")
    p.add_argument("--intrinsics", choices=["hard", "soft", "none"], default="hard",
                   help="hard: X's scale+exponents frozen on every frame; soft: L2-tied; none: free")
    p.add_argument("--w-label", type=float, default=1.0, help="weight of point-ownership loss")
    p.add_argument("--w-intr", type=float, default=10.0, help="weight of soft intrinsic tie")
    p.add_argument("--iters-x", type=int, default=1000, help="refinement iterations on X")
    p.add_argument("--iters-pose", type=int, default=200, help="pose-only iterations per frame")
    p.add_argument("--iters-full", type=int, default=500, help="pose+deformation iterations per frame")
    p.add_argument("--pose-lr-mult", type=float, default=5.0, help="LR multiplier for the pose stage")
    p.add_argument("--transfer", choices=["procrustes", "none"], default="procrustes",
                   help="'none' = plain warm start from the previous frame (for ablation)")
    p.add_argument("--mesh-res", type=int, default=40)
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def schedule(a, n_frames):
    if a.frames:
        return [int(f) for f in a.frames.split(",") if int(f) != a.ref]
    tgt = n_frames - 1 if a.target < 0 else a.target
    step = a.stride if tgt >= a.ref else -a.stride
    fr = list(range(a.ref + step, tgt + (1 if step > 0 else -1), step))
    if fr and fr[-1] != tgt:
        fr.append(tgt)
    return fr


def save_frame(out, t, h, verts, faces, res):
    stem = os.path.join(out, f"frame_{t:04d}")
    h.save_npz(stem + ".npz")
    trimesh.Trimesh(verts, faces, process=False).export(stem + "_mesh.ply")
    try:
        h.get_mesh(0, resolution=res).export(stem + "_sq.ply")
    except Exception as e:  # mesh export is only for viewing
        print(f"  (could not export primitive mesh: {e})")


def main():
    a = parse()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device

    anime = read_anime(a.anime, up=a.up)
    faces = anime.faces
    vX = anime.frame(a.ref)
    print(f"{a.anime}: {anime.n_frames} frames, {len(anime.verts0)} verts, ref frame {a.ref}")

    # The same 4096 material points on every frame -> exact correspondence.
    samples = sample_shared_surface(vX, faces, device=dev, seed=a.seed)
    surfX = samples.points(vX, faces)
    norm = normalization_from(surfX)  # X's frame, used for all frames

    # --- X: network prediction + normal refinement --------------------------
    if a.init_npz:
        h0 = PredictionHandler.from_npz(a.init_npz)
    else:
        h0 = predict(load_model(a.ckpt, dev), surfX, dev)
    hX = single_handler(h0, 0, surfX, f"frame_{a.ref}")
    volX, occX = volume_points(vX, faces, seed=a.seed)
    optX = ConsistentSQOptimization(hX, surfX, volX, occX, norm, device=dev)
    print(f"X init: {evaluate(optX)}")
    run_stage(optX, POSE + DEFORM + INTRINSIC, a.iters_x, log_every=a.log_every, tag="X")
    mX = evaluate(optX)
    optX.update_handler()
    labels = surface_labels(optX)
    ref = optX.raw_intrinsics()
    exist = np.asarray(hX.exist[0]).reshape(-1) > 0.5
    print(f"X fitted: {mX} | {exist.sum()} primitives")
    save_frame(a.out, a.ref, hX, vX, faces, a.mesh_res)
    np.save(os.path.join(a.out, "labels.npy"), labels)
    report = {"ref": a.ref, "n_primitives": int(exist.sum()), "intrinsics": a.intrinsics,
              "frames": {a.ref: mX}}

    # --- every other frame, chained -----------------------------------------
    prev_h, prev_pts = hX, surfX
    pose_mult = {n: a.pose_lr_mult for n in POSE}
    for t in schedule(a, anime.n_frames):
        vY = anime.frame(t)
        ptsY = samples.points(vY, faces)
        h = single_handler(prev_h, 0, ptsY, f"frame_{t}")
        if a.transfer == "procrustes":
            transfer_by_procrustes(h, labels, prev_pts, ptsY)

        volY, occY = volume_points(vY, faces, seed=a.seed + t)
        opt = ConsistentSQOptimization(h, ptsY, volY, occY, norm, labels=labels, ref_intrinsics=ref,
                                       intrinsics=a.intrinsics, w_label=a.w_label, w_intr=a.w_intr,
                                       device=dev)
        m0 = evaluate(opt)
        run_stage(opt, POSE, a.iters_pose, lr_mult=pose_mult, log_every=a.log_every, tag=f"{t} pose")
        run_stage(opt, POSE + DEFORM + INTRINSIC, a.iters_full, log_every=a.log_every, tag=f"{t} full")
        m = evaluate(opt)
        opt.update_handler()

        # how far the "fundamental" parameters drifted from X (0 for --intrinsics hard)
        m["max_rel_scale_diff"] = float(np.max(np.abs(h.scale[0][exist] / hX.scale[0][exist] - 1)))
        m["max_exponent_diff"] = float(np.max(np.abs(h.exponents[0][exist] - hX.exponents[0][exist])))
        m["iou_after_transfer"] = m0["iou"]
        print(f"frame {t:4d}: iou {m0['iou']:.3f} -> {m['iou']:.3f}  label {m.get('label', 0):.4f}  "
              f"scale drift {m['max_rel_scale_diff']:.2e}")
        report["frames"][t] = m
        save_frame(a.out, t, h, vY, faces, a.mesh_res)
        prev_h, prev_pts = h, ptsY

    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"done -> {a.out}")


if __name__ == "__main__":
    main()
