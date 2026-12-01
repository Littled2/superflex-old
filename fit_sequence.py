"""Consistent superquadrics over a DeformingThings4D sequence: the final method only.

  python fit_sequence.py --anime <seq.anime> --out <dir> [--eval]

What it does
  Pass 1 (shape-free, written to <out>/shape_free):
      the network decomposes frame 0, which is then refined. Every later frame starts from the
      previous one, moved by per-primitive Procrustes, and is refined with size, roundness and
      taper free.
  Average:
      each primitive's size, roundness and taper, averaged over all frames of pass 1 (Nyana's idea).
  Pass 2 (the result, written to <out>):
      frame 0 of pass 1 with the averaged shape, which then stays fixed on every frame.
      Later frames: Procrustes transfer, then refinement with free bending and a pose anchor
      pulling each primitive towards where its own points moved.

Inside/outside points for the IoU loss use Nyana's recipe: the mesh is sealed before it is filled
(close gaps by 3 voxels, fill, shrink back) and the same random seed is used on every frame.

Gives the same result as run_dt4d.py with
  --intrinsics none --volume nyana                                       (pass 1)
  --shape-ref <pass 1> --taper freeze-x --bend full --w-pose-anchor 10 --volume nyana   (pass 2)
--no-average-shape skips pass 1 and fixes the shape to frame 0's own fit instead.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from run_dt4d import save_frame
from sfdt4d.consistent import (ConsistentSQOptimization, PredictionHandler, load_model, predict,
                               single_handler, run_stage, evaluate, surface_labels,
                               transfer_by_procrustes, bend_channel_for_longest_axis,
                               POSE, DEFORM, INTRINSIC)
from sfdt4d.dt4d import read_anime, sample_shared_surface, volume_points, normalization_from
from sfdt4d.metrics import frame_files

ITERS_X = 1000      # refinement steps on frame 0
ITERS_POSE = 200    # pose-only steps per later frame
ITERS_FULL = 500    # then steps on everything allowed, per later frame
POSE_LR_MULT = 5.0  # learning-rate multiplier for the pose-only steps
SEAL = 3            # voxels used to close gaps in the mesh before filling


def inside_outside(verts, faces, seed):
    """Nyana's volume points: sealed fill, the same seed on every frame."""
    return volume_points(verts, faces, seed=seed, seal=SEAL)


def average_shape(run_dir):
    """Each primitive's size, roundness and taper, averaged over every frame of a run."""
    hs = [PredictionHandler.from_npz(f) for _, f in frame_files(run_dir)]
    return {k: np.mean([np.asarray(getattr(h, k)[0]) for h in hs], axis=0)
            for k in ("scale", "exponents", "tapering")}


def fit_sequence(a, anime, samples, norm, out, h0, shape_free, shape_avg=None, w_pose_anchor=0.0):
    """One pass over the sequence, frame 0 first, then each frame from the previous one.

    shape_free: size, roundness and taper may change on later frames (pass 1).
                Otherwise they are fixed: to shape_avg if given, else to frame 0's fit.
    """
    os.makedirs(out, exist_ok=True)
    faces, t_start = anime.faces, time.time()

    # --- frame 0 -------------------------------------------------------------
    v0 = anime.frame(0)
    pts0 = samples.points(v0, faces)
    h0 = single_handler(h0, 0, pts0, "frame_0")
    if shape_avg is not None:
        for k, v in shape_avg.items():
            getattr(h0, k)[0] = v
    vol, occ = inside_outside(v0, faces, a.seed)
    opt = ConsistentSQOptimization(h0, pts0, vol, occ, norm, taper_mode="on", bend_mode="full", device=a.device)
    if shape_avg is not None:  # the averaged shape stays fixed, as on later frames
        opt.frozen |= set(INTRINSIC) | {"raw_tapering"}
    run_stage(opt, POSE + DEFORM + INTRINSIC, ITERS_X, tag="frame 0")
    report = {0: evaluate(opt)}
    opt.update_handler()
    labels = surface_labels(opt)                 # which primitive owns each tracked point
    fixed_shape = opt.raw_intrinsics()           # size and roundness held on later frames
    frame0_deform = {k: v.detach().clone() for k, v in opt.deform_features().items()}
    bend_axis = bend_channel_for_longest_axis(np.asarray(h0.scale[0]))
    save_frame(out, 0, h0, v0, faces, a.mesh_res)
    np.save(os.path.join(out, "labels.npy"), labels)
    print(f"frame 0: iou {report[0]['iou']:.3f}, {int((np.asarray(h0.exist[0]) > 0.5).sum())} primitives")

    # --- later frames ----------------------------------------------------------
    frames = list(range(a.stride, anime.n_frames, a.stride))
    if frames and frames[-1] != anime.n_frames - 1:
        frames.append(anime.n_frames - 1)
    h, pts = h0, pts0
    for t in frames:
        v = anime.frame(t)
        pts_t = samples.points(v, faces)
        h = single_handler(h, 0, pts_t, f"frame_{t}")
        transfer_by_procrustes(h, labels, pts, pts_t)   # move each primitive with its own points
        vol, occ = inside_outside(v, faces, a.seed)
        opt = ConsistentSQOptimization(
            h, pts_t, vol, occ, norm, labels=labels, ref_intrinsics=fixed_shape, bend_axis=bend_axis,
            ref_deform=frame0_deform, device=a.device,
            intrinsics="none" if shape_free else "hard",
            taper_mode="on" if shape_free else "freeze-x",
            bend_mode="full",
            w_pose_anchor=w_pose_anchor)
        run_stage(opt, POSE, ITERS_POSE, lr_mult={n: POSE_LR_MULT for n in POSE}, tag=f"{t} pose")
        run_stage(opt, POSE + DEFORM + INTRINSIC, ITERS_FULL, tag=f"{t} full")
        report[t] = evaluate(opt)
        opt.update_handler()
        save_frame(out, t, h, v, faces, a.mesh_res)
        print(f"frame {t}: iou {report[t]['iou']:.3f}")
        pts = pts_t

    # --- files the evaluator needs ---------------------------------------------
    np.savez(os.path.join(out, "samples.npz"), face_idx=samples.face_idx, bary=samples.bary)
    meta = {"script": "fit_sequence.py", "args": vars(a), "anime": os.path.abspath(a.anime), "up": a.up, "ref": 0,
            "seed": a.seed, "norm_translation": np.asarray(norm[0]).tolist(), "norm_scale": float(norm[1]),
            "frames": [0] + frames, "independent": False, "shape_free": shape_free,
            "w_pose_anchor": w_pose_anchor, "volume": "nyana"}
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=2)
    json.dump({"frames": report, "seconds_total": time.time() - t_start},
              open(os.path.join(out, "report.json"), "w"), indent=2)
    print(f"done -> {out}  ({time.time() - t_start:.0f}s)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--anime", required=True, help="path to a .anime file")
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default="checkpoints/superflex", help="folder with ckpt.pt + config.yaml")
    p.add_argument("--up", choices=["y", "z"], default="y", help="up axis of the .anime data")
    p.add_argument("--stride", type=int, default=1, help="frame step between fits")
    p.add_argument("--w-pose-anchor", type=float, default=10.0, help="strength of the pose anchor")
    p.add_argument("--no-average-shape", action="store_true",
                   help="skip pass 1 and fix the shape to frame 0's own fit")
    p.add_argument("--eval", action="store_true", help="score the result against the ground truth when done")
    p.add_argument("--mesh-res", type=int, default=40, help="resolution of the exported primitive meshes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    set_seed = lambda: (torch.manual_seed(a.seed), np.random.seed(a.seed), random.seed(a.seed))
    set_seed()

    anime = read_anime(a.anime, up=a.up)
    print(f"{a.anime}: {anime.n_frames} frames")
    # the same 4096 points on the surface in every frame -> exact correspondence
    samples = sample_shared_surface(anime.frame(0), anime.faces, device=a.device, seed=a.seed)
    norm = normalization_from(samples.points(anime.frame(0), anime.faces))  # frame 0's, for every frame
    network_guess = predict(load_model(a.ckpt, a.device), samples.points(anime.frame(0), anime.faces), a.device)

    if a.no_average_shape:
        fit_sequence(a, anime, samples, norm, a.out, network_guess, shape_free=False, w_pose_anchor=a.w_pose_anchor)
    else:
        free = os.path.join(a.out, "shape_free")
        fit_sequence(a, anime, samples, norm, free, network_guess, shape_free=True)
        set_seed()
        start = PredictionHandler.from_npz(os.path.join(free, "frame_0000.npz"))
        fit_sequence(a, anime, samples, norm, a.out, start, shape_free=False,
                     shape_avg=average_shape(free), w_pose_anchor=a.w_pose_anchor)

    if a.eval:
        from sfdt4d.metrics import evaluate_run
        evaluate_run(a.out, device=a.device, seal=SEAL, tag="sealed")


if __name__ == "__main__":
    main()
