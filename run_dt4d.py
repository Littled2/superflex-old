"""Fit one set of SuperFlex superquadrics to a DeformingThings4D sequence.

The reference frame X is decomposed by the network and refined. Every other
frame reuses X's primitives (same slots, same count, shared scale/exponents),
moved onto that frame by per-primitive Procrustes and then refined.
Frames are visited in order, each starting from the previous result, so a
large total deformation is split into small steps.

Example:
  python run_dt4d.py --anime data/DT4D/animals/bear3EP_Agression/bear3EP_Agression.anime \
      --target 60 --stride 5 --out results/bear_agression

Baselines:
  --preset initial   plain warm start: no Procrustes, no label loss, free intrinsics
  --independent      run the network + refinement on every frame separately (no correspondence)
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import trimesh

from sfdt4d.dt4d import read_anime, sample_shared_surface, volume_points, normalization_from
from sfdt4d.consistent import (ConsistentSQOptimization, PredictionHandler, load_model, predict,
                               single_handler, run_stage, evaluate, surface_labels,
                               transfer_by_procrustes, bend_channel_for_longest_axis,
                               POSE, DEFORM, INTRINSIC, TAPER_MODES, BEND_MODES)

PRESETS = {
    # what the group ran first: chained warm start only
    "initial": {"transfer": "none", "intrinsics": "none", "w_label": 0.0},
}



def vol_points(a, verts, faces, t):
    """Volume points + occupancy for frame t, Edward's recipe or Nyana's (--volume)."""
    if a.volume == "nyana":
        return volume_points(verts, faces, seed=a.seed, seal=3)
    return volume_points(verts, faces, seed=a.seed + t)

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--anime", required=True, help="path to a .anime file")
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default="checkpoints/superflex", help="folder with ckpt.pt + config.yaml")
    p.add_argument("--shape-ref", default=None,
                   help="results folder of an earlier run with the same frame X (e.g. --intrinsics none): start from "
                        "its frame X and fix size, roundness and taper to each primitive's average over its frames")
    p.add_argument("--init-npz", default=None,
                   help="skip the network: start X from item 0 of this PredictionHandler .npz")
    p.add_argument("--ref", type=int, default=0, help="reference frame X")
    p.add_argument("--target", type=int, default=-1, help="last frame to fit (-1 = last)")
    p.add_argument("--stride", type=int, default=1, help="frame step between fits")
    p.add_argument("--frames", default=None,
                   help="explicit comma list, fitted in this order (overrides --target/--stride)")
    p.add_argument("--up", choices=["y", "z"], default="y", help="up axis of the .anime data")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="baseline preset; overrides the flags it sets")
    p.add_argument("--independent", action="store_true",
                   help="baseline: network + refinement on every frame separately")
    p.add_argument("--intrinsics", choices=["hard", "soft", "none"], default="hard",
                   help="hard: X's scale+exponents frozen on every frame; soft: L2-tied; none: free")
    p.add_argument("--w-label", type=float, default=1.0, help="weight of point-ownership loss")
    p.add_argument("--w-intr", type=float, default=10.0, help="weight of soft intrinsic tie")
    # hard constraints on deformation
    p.add_argument("--taper", choices=TAPER_MODES, default="on",
                   help="on: free per frame; off: disabled everywhere (X too); freeze-x: X's value on every frame")
    p.add_argument("--bend", choices=BEND_MODES, default="full",
                   help="full: all 3 bending channels free per frame; single: only the channel along each "
                        "primitive's longest axis; off: disabled everywhere (X too); freeze-x: X's value")
    # soft regularisers (frames after X only)
    p.add_argument("--w-pose-anchor", type=float, default=0.0,
                   help="pull pose towards its Procrustes-transferred value")
    p.add_argument("--w-deform-temporal", type=float, default=0.0,
                   help="pull taper/bend towards the previous frame's fit")
    p.add_argument("--w-deform-x", type=float, default=0.0,
                   help="pull taper/bend towards X's fit")
    p.add_argument("--w-deform-l1", type=float, default=0.0,
                   help="L1 penalty on the change in taper/bend from the previous frame (sparse changes)")
    p.add_argument("--iters-x", type=int, default=1000, help="refinement iterations on X")
    p.add_argument("--iters-pose", type=int, default=200, help="pose-only iterations per frame")
    p.add_argument("--iters-full", type=int, default=500, help="pose+deformation iterations per frame")
    p.add_argument("--pose-lr-mult", type=float, default=5.0, help="LR multiplier for the pose stage")
    p.add_argument("--transfer", choices=["procrustes", "none"], default="procrustes",
                   help="'none' = plain warm start from the previous frame (for ablation)")
    p.add_argument("--mesh-res", type=int, default=40)
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--eval", action="store_true", help="run sfdt4d.metrics on the output when done")
    p.add_argument("--eval-mesh-res", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--volume", choices=["edward", "nyana"], default="edward",
                   help="inside/outside points for the IoU loss: edward = unsealed fill, new seed per frame; "
                        "nyana = her sealed fill (close gaps by 3 voxels, fill, shrink back), seed 0 on every frame")
    a = p.parse_args(argv)
    if a.preset:
        for k, v in PRESETS[a.preset].items():
            setattr(a, k, v)
    return a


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


def save_run_meta(a, samples, norm, frames, extra=None):
    """Everything sfdt4d.metrics needs to re-evaluate this run without guessing."""
    np.savez(os.path.join(a.out, "samples.npz"), face_idx=samples.face_idx, bary=samples.bary)
    meta = {"args": vars(a), "anime": os.path.abspath(a.anime), "up": a.up, "ref": a.ref, "seed": a.seed,
            "norm_translation": np.asarray(norm[0]).tolist(), "norm_scale": float(norm[1]),
            "frames": [a.ref] + list(frames), "independent": bool(a.independent)}
    meta.update(extra or {})
    with open(os.path.join(a.out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def run_independent(a, anime, samples, norm, dev):
    """Baseline 2: every frame is decomposed from scratch, exactly like X."""
    faces, model = anime.faces, load_model(a.ckpt, dev)
    frames = [a.ref] + schedule(a, anime.n_frames)
    report = {"ref": a.ref, "mode": "independent", "frames": {}}
    for t in frames:
        t0 = time.time()
        v = anime.frame(t)
        pts = samples.points(v, faces)
        h = single_handler(predict(model, pts, dev), 0, pts, f"frame_{t}")
        vol, occ = vol_points(a, v, faces, t)
        # each frame gets its own normalisation, as stock SuperFlex would
        # per-frame constraints (single/freeze-x) need a reference, so only on/off apply here
        opt = ConsistentSQOptimization(h, pts, vol, occ, normalization_from(pts), device=dev,
                                       taper_mode="off" if a.taper == "off" else "on",
                                       bend_mode="off" if a.bend == "off" else "full")
        run_stage(opt, POSE + DEFORM + INTRINSIC, a.iters_x, log_every=a.log_every, tag=f"{t} indep")
        m = evaluate(opt)
        opt.update_handler()
        m["n_primitives"] = int((np.asarray(h.exist[0]).reshape(-1) > 0.5).sum())
        m["seconds"] = time.time() - t0
        print(f"frame {t:4d}: iou {m['iou']:.3f}  {m['n_primitives']} primitives")
        report["frames"][t] = m
        save_frame(a.out, t, h, v, faces, a.mesh_res)
    save_run_meta(a, samples, norm, frames[1:])
    return report


def main(argv=None):
    a = parse(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    t_start = time.time()

    anime = read_anime(a.anime, up=a.up)
    faces = anime.faces
    vX = anime.frame(a.ref)
    print(f"{a.anime}: {anime.n_frames} frames, {len(anime.verts0)} verts, ref frame {a.ref}")

    # The same 4096 material points on every frame -> exact correspondence.
    samples = sample_shared_surface(vX, faces, device=dev, seed=a.seed)
    surfX = samples.points(vX, faces)
    norm = normalization_from(surfX)  # X's frame, used for all frames

    if a.independent:
        report = run_independent(a, anime, samples, norm, dev)
        return finish(a, report, t_start)

    # constraint modes that also apply to X ("off" removes the deformation entirely)
    x_taper = "off" if a.taper == "off" else "on"
    x_bend = "off" if a.bend == "off" else "full"

    # --- X: network prediction + normal refinement --------------------------
    shape_avg = None
    if a.shape_ref:
        # Nyana's average-shape reference: start from the reference run's own frame X (same
        # primitive slots) and replace each primitive's size, roundness and taper with its
        # average over every frame of that run.
        from sfdt4d.metrics import frame_files
        ff = dict(frame_files(a.shape_ref))
        if a.ref not in ff:
            raise FileNotFoundError(f"{a.shape_ref} has no frame {a.ref}")
        hs = [PredictionHandler.from_npz(f) for _, f in sorted(ff.items())]
        h0 = PredictionHandler.from_npz(ff[a.ref])
        shape_avg = {k: np.mean([np.asarray(getattr(h, k)[0]) for h in hs], axis=0)
                     for k in ("scale", "exponents", "tapering")}
        print(f"shape reference: average over {len(hs)} frames of {a.shape_ref}")
    elif a.init_npz:
        h0 = PredictionHandler.from_npz(a.init_npz)
    else:
        h0 = predict(load_model(a.ckpt, dev), surfX, dev)
    hX = single_handler(h0, 0, surfX, f"frame_{a.ref}")
    if shape_avg is not None:
        for k, v in shape_avg.items():
            getattr(hX, k)[0] = v
    volX, occX = vol_points(a, vX, faces, 0)
    optX = ConsistentSQOptimization(hX, surfX, volX, occX, norm, taper_mode=x_taper, bend_mode=x_bend,
                                    device=dev)
    print(f"X init: {evaluate(optX)}")
    if shape_avg is not None:
        # re-fit frame X with the averaged shape held fixed, as later frames will be
        optX.frozen |= set(INTRINSIC) | {"raw_tapering"}
    run_stage(optX, POSE + DEFORM + INTRINSIC, a.iters_x, log_every=a.log_every, tag="X")
    mX = evaluate(optX)
    optX.update_handler()
    labels = surface_labels(optX)
    ref = optX.raw_intrinsics()
    ref_deform = {k: v.detach().clone() for k, v in optX.deform_features().items()}
    exist = np.asarray(hX.exist[0]).reshape(-1) > 0.5
    bend_axis = bend_channel_for_longest_axis(np.asarray(hX.scale[0]))
    print(f"X fitted: {mX} | {exist.sum()} primitives")
    save_frame(a.out, a.ref, hX, vX, faces, a.mesh_res)
    np.save(os.path.join(a.out, "labels.npy"), labels)
    report = {"ref": a.ref, "n_primitives": int(exist.sum()), "intrinsics": a.intrinsics,
              "frames": {a.ref: mX}}

    # --- every other frame, chained -----------------------------------------
    prev_h, prev_pts = hX, surfX
    pose_mult = {n: a.pose_lr_mult for n in POSE}
    frames = schedule(a, anime.n_frames)
    for t in frames:
        t0 = time.time()
        vY = anime.frame(t)
        ptsY = samples.points(vY, faces)
        h = single_handler(prev_h, 0, ptsY, f"frame_{t}")
        if a.transfer == "procrustes":
            transfer_by_procrustes(h, labels, prev_pts, ptsY)

        volY, occY = vol_points(a, vY, faces, t)
        opt = ConsistentSQOptimization(h, ptsY, volY, occY, norm, labels=labels, ref_intrinsics=ref,
                                       intrinsics=a.intrinsics, w_label=a.w_label, w_intr=a.w_intr,
                                       taper_mode=a.taper, bend_mode=a.bend, bend_axis=bend_axis,
                                       ref_deform=ref_deform, w_pose_anchor=a.w_pose_anchor,
                                       w_deform_temporal=a.w_deform_temporal, w_deform_x=a.w_deform_x,
                                       w_deform_l1=a.w_deform_l1, device=dev)
        m0 = evaluate(opt)
        run_stage(opt, POSE, a.iters_pose, lr_mult=pose_mult, log_every=a.log_every, tag=f"{t} pose")
        run_stage(opt, POSE + DEFORM + INTRINSIC, a.iters_full, log_every=a.log_every, tag=f"{t} full")
        m = evaluate(opt)
        opt.update_handler()

        # how far the "fundamental" parameters drifted from X (0 for --intrinsics hard)
        m["max_rel_scale_diff"] = float(np.max(np.abs(h.scale[0][exist] / hX.scale[0][exist] - 1)))
        m["max_exponent_diff"] = float(np.max(np.abs(h.exponents[0][exist] - hX.exponents[0][exist])))
        m["iou_after_transfer"] = m0["iou"]
        m["seconds"] = time.time() - t0
        print(f"frame {t:4d}: iou {m0['iou']:.3f} -> {m['iou']:.3f}  label {m.get('label', 0):.4f}  "
              f"scale drift {m['max_rel_scale_diff']:.2e}")
        report["frames"][t] = m
        save_frame(a.out, t, h, vY, faces, a.mesh_res)
        prev_h, prev_pts = h, ptsY

    save_run_meta(a, samples, norm, frames, {"bend_axis": bend_axis.tolist()})
    return finish(a, report, t_start)


def finish(a, report, t_start):
    report["seconds_total"] = time.time() - t_start
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    if a.eval:
        from sfdt4d.metrics import evaluate_run
        evaluate_run(a.out, device=a.device, mesh_res=a.eval_mesh_res)
    print(f"done -> {a.out}  ({report['seconds_total']:.0f}s)")
    return report


if __name__ == "__main__":
    main()
