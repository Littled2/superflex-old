"""Consistent superquadrics over a DeformingThings4D animation.

  python run_me.py        (set the animation and output folder in the settings below)

What it does
  Pass 1 (shape free, written to OUT_FOLDER/shape_free):
      the network decomposes frame 0, which is then refined. Every later frame starts from the
      previous one, moved by per-primitive Procrustes, and is refined with size, roundness and
      taper free.
  Average:
      each primitive's size, roundness and taper, averaged over all frames of pass 1 (Nyana's idea).
  Pass 2 (the result, written to OUT_FOLDER):
      frame 0 of pass 1 with the averaged shape, which then stays fixed on every frame.
      Later frames: Procrustes transfer, then refinement with free bending and a pose anchor
      pulling each primitive towards where its own points moved.

Inside/outside points for the IoU loss use Nyana's recipe: the mesh is sealed before it is filled
(close gaps by 3 voxels, fill, shrink back) and the same random seed is used on every frame.

AVERAGE_SHAPE = False skips pass 1 and fixes the shape to frame 0's own fit instead.
"""
import json
import os
from glob import glob
import random
import time

import numpy as np
import torch

from sfdt4d.consistent_old import (ConsistentSQOptimization, PredictionHandler, load_model, predict,
                               single_handler, run_stage, evaluate, surface_labels,
                               transfer_by_procrustes, POSE, DEFORMATION, SHAPE)
from sfdt4d.dt4d_old import read_anime, sample_tracked_points, inside_outside_points, normalisation_from

# --- settings ---------------------------------------------------------------
ANIMATION_PATH = "data/DT4D/animals/duck_fly/duck_fly.anime"
OUT_FOLDER = "results/duck_fly"
CHECKPOINT_FOLDER = "checkpoints/superflex"   # SuperFlex's ckpt.pt + config.yaml
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EVALUATE = True               # score the result against the ground truth when done
AVERAGE_SHAPE = True          # Nyana's average shape (pass 1 + average); False = frame 0's shape

POSE_ANCHOR_WEIGHT = 10.0
STEPS_FRAME_0 = 1000          # refinement steps on frame 0
STEPS_POSE_ONLY = 200         # pose-only steps on each later frame
STEPS_ALL = 500               # then steps on everything that is not fixed, on each later frame
POSE_LEARNING_RATE_BOOST = 5.0  # learning-rate multiplier for the pose-only steps
SEAL_VOXELS = 3               # voxels used to close gaps in the mesh before filling
FRAME_STEP = 1                # fit every frame
SEED = 0


def average_shape(run_folder):
    """Each primitive's size, roundness and taper, averaged over every frame of a run."""
    handlers = [PredictionHandler.from_npz(path) for path in sorted(glob(os.path.join(run_folder, "frame_*.npz")))]
    return {key: np.mean([np.asarray(getattr(handler, key)[0]) for handler in handlers], axis=0)
            for key in ("scale", "exponents", "tapering")}


def save_frame(out_folder, frame, handler):
    handler.save_npz(os.path.join(out_folder, f"frame_{frame:04d}.npz"))


def fit_animation(animation, tracked_points, normalisation, out_folder, start_handler, shape_free,
                  averaged_shape=None, pose_anchor_weight=0.0):
    """One pass over the animation: frame 0 first, then each frame starting from the previous one.

    shape_free: size, roundness and taper may change on later frames (pass 1).
                Otherwise they are fixed: to averaged_shape if given, else to frame 0's fit.
    """
    os.makedirs(out_folder, exist_ok=True)
    faces, start_time = animation.faces, time.time()

    # --- frame 0 -------------------------------------------------------------
    vertices = animation.frame(0)
    surface_points = tracked_points.points(vertices, faces)
    handler = single_handler(start_handler, 0, surface_points, "frame_0")
    if averaged_shape is not None:
        for key, value in averaged_shape.items():
            getattr(handler, key)[0] = value
    volume, occupancy = inside_outside_points(vertices, faces, seed=SEED, seal_voxels=SEAL_VOXELS)
    # with the averaged shape, it stays fixed here too, as on later frames
    optimiser = ConsistentSQOptimization(handler, surface_points, volume, occupancy, normalisation,
                                         fix_shape=averaged_shape is not None, device=DEVICE)
    run_stage(optimiser, POSE + DEFORMATION + SHAPE, STEPS_FRAME_0, tag="frame 0")
    report = {0: evaluate(optimiser)}
    optimiser.update_handler()
    labels = surface_labels(optimiser)            # which primitive owns each tracked point
    frame_0_shape = optimiser.current_shape()     # size and roundness held on later frames
    save_frame(out_folder, 0, handler)
    np.save(os.path.join(out_folder, "labels.npy"), labels)
    print(f"frame 0: iou {report[0]['iou']:.3f}, {int((np.asarray(handler.exist[0]) > 0.5).sum())} primitives")

    # --- later frames ----------------------------------------------------------
    frames = list(range(FRAME_STEP, animation.n_frames, FRAME_STEP))
    if frames and frames[-1] != animation.n_frames - 1:
        frames.append(animation.n_frames - 1)
    previous_points = surface_points
    for frame in frames:
        vertices = animation.frame(frame)
        surface_points = tracked_points.points(vertices, faces)
        handler = single_handler(handler, 0, surface_points, f"frame_{frame}")
        transfer_by_procrustes(handler, labels, previous_points, surface_points)  # move with own points
        volume, occupancy = inside_outside_points(vertices, faces, seed=SEED, seal_voxels=SEAL_VOXELS)
        optimiser = ConsistentSQOptimization(handler, surface_points, volume, occupancy, normalisation,
                                             labels=labels, fix_shape=not shape_free,
                                             shape=None if shape_free else frame_0_shape,
                                             pose_anchor_weight=pose_anchor_weight, device=DEVICE)
        run_stage(optimiser, POSE, STEPS_POSE_ONLY,
                  learning_rate_multiplier={name: POSE_LEARNING_RATE_BOOST for name in POSE}, tag=f"{frame} pose")
        run_stage(optimiser, POSE + DEFORMATION + SHAPE, STEPS_ALL, tag=f"{frame} all")
        report[frame] = evaluate(optimiser)
        optimiser.update_handler()
        save_frame(out_folder, frame, handler)
        print(f"frame {frame}: iou {report[frame]['iou']:.3f}")
        previous_points = surface_points

    # --- files the evaluator needs ---------------------------------------------
    np.savez(os.path.join(out_folder, "samples.npz"), face_idx=tracked_points.face_idx, bary=tracked_points.bary)
    metadata = {"script": "run_me.py", "anime": os.path.abspath(ANIMATION_PATH),
                "seed": SEED,
                "norm_translation": np.asarray(normalisation[0]).tolist(), "norm_scale": float(normalisation[1]),
                "frames": [0] + frames, "shape_free": shape_free,
                "pose_anchor_weight": pose_anchor_weight, "volume": "nyana"}
    json.dump(metadata, open(os.path.join(out_folder, "run_meta.json"), "w"), indent=2)
    json.dump({"frames": report, "seconds_total": time.time() - start_time},
              open(os.path.join(out_folder, "report.json"), "w"), indent=2)
    print(f"done -> {out_folder}  ({time.time() - start_time:.0f}s)")


def set_seed():
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)


def main():
    set_seed()
    animation = read_anime(ANIMATION_PATH)
    print(f"{ANIMATION_PATH}: {animation.n_frames} frames")
    # the same 4096 points on the surface in every frame -> exact correspondence between frames
    tracked_points = sample_tracked_points(animation.frame(0), animation.faces, device=DEVICE, seed=SEED)
    frame_0_points = tracked_points.points(animation.frame(0), animation.faces)
    normalisation = normalisation_from(frame_0_points)  # frame 0's centre and size, used for every frame
    network_guess = predict(load_model(CHECKPOINT_FOLDER, DEVICE), frame_0_points, DEVICE)

    if AVERAGE_SHAPE:
        shape_free_folder = os.path.join(OUT_FOLDER, "shape_free")
        fit_animation(animation, tracked_points, normalisation, shape_free_folder, network_guess, shape_free=True)
        set_seed()  # pass 2 starts from the same random state as a separate run would
        start = PredictionHandler.from_npz(os.path.join(shape_free_folder, "frame_0000.npz"))
        fit_animation(animation, tracked_points, normalisation, OUT_FOLDER, start, shape_free=False,
                      averaged_shape=average_shape(shape_free_folder), pose_anchor_weight=POSE_ANCHOR_WEIGHT)
    else:
        fit_animation(animation, tracked_points, normalisation, OUT_FOLDER, network_guess,
                      shape_free=False, pose_anchor_weight=POSE_ANCHOR_WEIGHT)

    if EVALUATE:
        from sfdt4d.metrics_old import evaluate_run
        evaluate_run(OUT_FOLDER, device=DEVICE, seal_voxels=SEAL_VOXELS)


if __name__ == "__main__":
    main()
