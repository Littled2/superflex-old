"""Fit one set of SuperFlex superquadrics to a DeformingThings4D sequence.

The reference frame X is decomposed by the network and refined. Every other
frame reuses X's primitives (same slots, same count, shared scale/exponents),
moved onto that frame by per-primitive Procrustes and then refined.
Frames are visited in order, each starting from the previous result, so a
large total deformation is split into small steps.

Best setting (fixed taper, free bending, pose anchor):
  python run_dt4d.py --anime <seq.anime> --out <dir> --taper freeze-x --bend full --w-pose-anchor 10 --volume nyana

Combined with Nyana's average shape (needs a size/shape-free run of the same sequence first):
  python run_dt4d.py --anime <seq.anime> --out <ref_dir> --intrinsics none --volume nyana
  python run_dt4d.py --anime <seq.anime> --out <dir> --shape-ref <ref_dir> \\
      --taper freeze-x --bend full --w-pose-anchor 10 --volume nyana

Options used only by rejected experiments and baselines are listed in their own group in --help.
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


# ------------------------------------------------------------- arguments ---

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    g = p.add_argument_group("input and output").add_argument
    g("--anime", required=True, help="path to a .anime file")
    g("--out", required=True)
    g("--ckpt", default="checkpoints/superflex", help="folder with ckpt.pt + config.yaml")
    g("--up", choices=["y", "z"], default="y", help="up axis of the .anime data")
    g("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g("--seed", type=int, default=0)
    g("--mesh-res", type=int, default=40, help="resolution of the exported primitive meshes")
    g("--log-every", type=int, default=0)
    g("--eval", action="store_true", help="score the run with sfdt4d.metrics when done")
    g("--eval-mesh-res", type=int, default=100)

    g = p.add_argument_group("frames").add_argument
    g("--ref", type=int, default=0, help="reference frame X")
    g("--target", type=int, default=-1, help="last frame to fit (-1 = last)")
    g("--stride", type=int, default=1, help="frame step between fits")
    g("--frames", default=None, help="explicit comma list, fitted in this order (overrides --target/--stride)")

    g = p.add_argument_group("method").add_argument
    g("--taper", choices=TAPER_MODES, default="on",
      help="on: free per frame; freeze-x: X's value on every frame (best); off: disabled everywhere")
    g("--bend", choices=BEND_MODES, default="full",
      help="full: free per frame (best); single: only along each primitive's longest axis; "
           "freeze-x: X's value; off: disabled everywhere")
    g("--w-pose-anchor", type=float, default=0.0,
      help="pull each primitive's pose towards its Procrustes-transferred value (best: 10)")
    g("--intrinsics", choices=["hard", "soft", "none"], default="hard",
      help="size and roundness after X - hard: fixed to X's; none: free (for a --shape-ref run); soft: L2-tied")
    g("--shape-ref", default=None,
      help="folder of a size/shape-free run (--intrinsics none) of the same sequence: start from its frame X "
           "and fix size, roundness and taper to each primitive's average over its frames (Nyana's idea)")
    g("--volume", choices=["edward", "nyana"], default="edward",
      help="inside/outside points for the IoU loss - edward: unsealed fill, new seed per frame; "
           "nyana: sealed fill (close gaps by 3 voxels, fill, shrink back), the same seed on every frame")
    g("--w-label", type=float, default=1.0, help="weight of the point-ownership (label) loss")

    g = p.add_argument_group("optimisation steps").add_argument
    g("--iters-x", type=int, default=1000, help="refinement steps on X")
    g("--iters-pose", type=int, default=200, help="pose-only steps per later frame")
    g("--iters-full", type=int, default=500, help="steps on everything allowed, per later frame")
    g("--pose-lr-mult", type=float, default=5.0, help="learning-rate multiplier for the pose-only steps")

    g = p.add_argument_group("rejected experiments and baselines (kept to reproduce earlier results)").add_argument
    g("--w-intr", type=float, default=10.0, help="weight of the --intrinsics soft tie")
    g("--w-deform-temporal", type=float, default=0.0, help="pull taper/bend towards the previous frame's fit")
    g("--w-deform-x", type=float, default=0.0, help="pull taper/bend towards X's fit")
    g("--w-deform-l1", type=float, default=0.0, help="L1 penalty on the frame-to-frame change in taper/bend")
    g("--transfer", choices=["procrustes", "none"], default="procrustes",
      help="none: plain warm start from the previous frame, no Procrustes move")
    g("--init-npz", default=None, help="skip the network: start X from item 0 of this PredictionHandler .npz")
    g("--preset", choices=sorted(PRESETS), default=None,
      help="initial: the group's first baseline (no Procrustes, no label loss, free size/shape)")
    g("--independent", action="store_true", help="baseline: network + refinement on every frame separately")

    a = p.parse_args(argv)
    for k, v in PRESETS.get(a.preset, {}).items():
        setattr(a, k, v)
    return a


# --------------------------------------------------------------- helpers ---

def vol_points(a, verts, faces, t):
    """Volume points + occupancy for frame t, Edward's recipe or Nyana's (--volume)."""
    if a.volume == "nyana":
        return volume_points(verts, faces, seed=a.seed, seal=3)
    return volume_points(verts, faces, seed=a.seed + t)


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


# ------------------------------------------------------- reference frame ---

class Reference:
    """Frame X after fitting: what every later frame is built from."""

    def __init__(self, h, pts, opt, metrics):
        self.h, self.pts, self.metrics = h, pts, metrics
        self.labels = surface_labels(opt)                      # which primitive owns each shared point
        self.intrinsics = opt.raw_intrinsics()                 # size/roundness to hold or tie to
        self.deform = {k: v.detach().clone() for k, v in opt.deform_features().items()}
        self.exist = np.asarray(h.exist[0]).reshape(-1) > 0.5
        self.bend_axis = bend_channel_for_longest_axis(np.asarray(h.scale[0]))


def starting_handler(a, surfX):
    """X's starting primitives, plus the averaged shape if --shape-ref is given (else None)."""
    if a.shape_ref:
        # Nyana's average shape: start from the reference run's own frame X (same primitive
        # slots) and replace each primitive's size, roundness and taper by its average over that run.
        from sfdt4d.metrics import frame_files
        ff = dict(frame_files(a.shape_ref))
        if a.ref not in ff:
            raise FileNotFoundError(f"{a.shape_ref} has no frame {a.ref}")
        hs = [PredictionHandler.from_npz(f) for _, f in sorted(ff.items())]
        avg = {k: np.mean([np.asarray(getattr(h, k)[0]) for h in hs], axis=0)
               for k in ("scale", "exponents", "tapering")}
        print(f"shape reference: average over {len(hs)} frames of {a.shape_ref}")
        return PredictionHandler.from_npz(ff[a.ref]), avg
    if a.init_npz:
        return PredictionHandler.from_npz(a.init_npz), None
    return predict(load_model(a.ckpt, a.device), surfX, a.device), None


def fit_reference(a, anime, surfX, norm):
    """Network guess (or --shape-ref / --init-npz) on X, then full refinement."""
    vX = anime.frame(a.ref)
    h0, shape_avg = starting_handler(a, surfX)
    hX = single_handler(h0, 0, surfX, f"frame_{a.ref}")
    if shape_avg is not None:
        for k, v in shape_avg.items():
            getattr(hX, k)[0] = v
    volX, occX = vol_points(a, vX, anime.faces, 0)
    # on X, "off" removes a deformation entirely; every other mode leaves it free
    opt = ConsistentSQOptimization(hX, surfX, volX, occX, norm, device=a.device,
                                   taper_mode="off" if a.taper == "off" else "on",
                                   bend_mode="off" if a.bend == "off" else "full")
    print(f"X init: {evaluate(opt)}")
    if shape_avg is not None:  # keep the averaged shape fixed, as it will be on later frames
        opt.frozen |= set(INTRINSIC) | {"raw_tapering"}
    run_stage(opt, POSE + DEFORM + INTRINSIC, a.iters_x, log_every=a.log_every, tag="X")
    metrics = evaluate(opt)
    opt.update_handler()
    X = Reference(hX, surfX, opt, metrics)
    print(f"X fitted: {metrics} | {X.exist.sum()} primitives")
    save_frame(a.out, a.ref, hX, vX, anime.faces, a.mesh_res)
    np.save(os.path.join(a.out, "labels.npy"), X.labels)
    return X


# ---------------------------------------------------------- later frames ---

def fit_frame(a, anime, samples, norm, X, prev_h, prev_pts, t):
    """Carry the previous frame's primitives to frame t, then refine: pose first, then everything allowed."""
    t0 = time.time()
    vY = anime.frame(t)
    ptsY = samples.points(vY, anime.faces)
    h = single_handler(prev_h, 0, ptsY, f"frame_{t}")
    if a.transfer == "procrustes":
        transfer_by_procrustes(h, X.labels, prev_pts, ptsY)

    volY, occY = vol_points(a, vY, anime.faces, t)
    opt = ConsistentSQOptimization(h, ptsY, volY, occY, norm, labels=X.labels, ref_intrinsics=X.intrinsics,
                                   intrinsics=a.intrinsics, w_label=a.w_label, w_intr=a.w_intr,
                                   taper_mode=a.taper, bend_mode=a.bend, bend_axis=X.bend_axis,
                                   ref_deform=X.deform, w_pose_anchor=a.w_pose_anchor,
                                   w_deform_temporal=a.w_deform_temporal, w_deform_x=a.w_deform_x,
                                   w_deform_l1=a.w_deform_l1, device=a.device)
    m0 = evaluate(opt)
    run_stage(opt, POSE, a.iters_pose, lr_mult={n: a.pose_lr_mult for n in POSE},
              log_every=a.log_every, tag=f"{t} pose")
    run_stage(opt, POSE + DEFORM + INTRINSIC, a.iters_full, log_every=a.log_every, tag=f"{t} full")
    m = evaluate(opt)
    opt.update_handler()

    # how far size and roundness drifted from X (0 for --intrinsics hard)
    ex = X.exist
    m["max_rel_scale_diff"] = float(np.max(np.abs(h.scale[0][ex] / X.h.scale[0][ex] - 1)))
    m["max_exponent_diff"] = float(np.max(np.abs(h.exponents[0][ex] - X.h.exponents[0][ex])))
    m["iou_after_transfer"] = m0["iou"]
    m["seconds"] = time.time() - t0
    print(f"frame {t:4d}: iou {m0['iou']:.3f} -> {m['iou']:.3f}  label {m.get('label', 0):.4f}  "
          f"scale drift {m['max_rel_scale_diff']:.2e}")
    save_frame(a.out, t, h, vY, anime.faces, a.mesh_res)
    return h, ptsY, m


# ------------------------------------------------------------------ main ---

def main(argv=None):
    a = parse(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    anime = read_anime(a.anime, up=a.up)
    vX = anime.frame(a.ref)
    print(f"{a.anime}: {anime.n_frames} frames, {len(anime.verts0)} verts, ref frame {a.ref}")
    # the same 4096 material points on every frame -> exact correspondence
    samples = sample_shared_surface(vX, anime.faces, device=a.device, seed=a.seed)
    surfX = samples.points(vX, anime.faces)
    norm = normalization_from(surfX)  # X's normalisation, used for every frame

    if a.independent:
        return finish(a, run_independent(a, anime, samples, norm, a.device), t_start)

    X = fit_reference(a, anime, surfX, norm)
    report = {"ref": a.ref, "n_primitives": int(X.exist.sum()), "intrinsics": a.intrinsics,
              "frames": {a.ref: X.metrics}}
    frames = schedule(a, anime.n_frames)
    h, pts = X.h, X.pts
    for t in frames:  # chained: each frame starts from the previous one
        h, pts, report["frames"][t] = fit_frame(a, anime, samples, norm, X, h, pts, t)

    save_run_meta(a, samples, norm, frames, {"bend_axis": X.bend_axis.tolist()})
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
