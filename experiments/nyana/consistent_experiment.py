"""
Fit SuperFlex primitives to every frame of a DeformingThings4D animation, keeping
the SAME primitives on the SAME body parts from frame to frame.

Needs dt4d_data.py and consistent_sq.py in the same folder.

How it works:
  frame 0   network guess -> optimise all parameters -> record which primitive
            owns each tracked surface point ("labels"), and its size/shape
  frame t   copy frame t-1's primitives -> move each one rigidly with its own
            points (Kabsch) -> optimise, with a label loss and the chosen
            constraint on size/shape -> save

Modes (what may change after frame 0):
  none    everything (pose, taper/bend, size/shape)
  soft    pose and taper/bend freely; size/shape pulled towards frame 0's (--w-intr)
  hard    pose and taper/bend; size/shape fixed to frame 0's
  rigid   pose only; size/shape fixed, taper/bend fixed

Usage (from the superflex folder, after `source env.sh`):
    python consistent_experiment.py --mode none
    python consistent_experiment.py --mode hard  --start-from outputs/duck_fly/c_none/frame_00.npz
    python consistent_experiment.py --mode soft  --start-from outputs/duck_fly/c_none/frame_00.npz
    python consistent_experiment.py --mode rigid --start-from outputs/duck_fly/c_none/frame_00.npz
    python compare_runs.py
    python compare_viewer.py outputs/duck_fly/c_*
"""
import argparse
import csv
import glob
import os
import random

import numpy as np
import torch

from superflex.utils.predictions_handler import PredictionHandler
from dt4d_data import read_anime, sample_shared_surface, volume_points, normalization_from
from consistent_sq import (ConsistentSQOptimization, load_model, predict, single_handler,
                           run_stage, evaluate, surface_labels, transfer_by_procrustes,
                           POSE, DEFORM, INTRINSIC)

ALL_PARAMETERS = POSE + DEFORM + INTRINSIC
LATER_FRAMES = {   # (what is optimised after frame 0, how size/shape are treated)
    "none":  (ALL_PARAMETERS, "none"),
    "soft":  (ALL_PARAMETERS, "soft"),
    "hard":  (POSE + DEFORM, "hard"),
    "rigid": (POSE, "hard"),
}


def shape_summary(handler):
    """The parameters of the existing primitives, for measuring frame-to-frame change."""
    exists = np.asarray(handler.exist[0]).reshape(-1) > 0.5
    return {
        "exists": exists,
        "scale": np.array(handler.scale[0][exists]),
        "exponents": np.array(handler.exponents[0][exists]),
        "tapering": np.array(handler.tapering[0][exists]),
        "bending": np.array(handler.bending[0][exists][:, 0::2]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(LATER_FRAMES), required=True)
    parser.add_argument("--anime", default="/home/nw487/MVP-Project/DeformingThings4D/DeformingThings4D/animals/duck_fly/duck_fly.anime")
    parser.add_argument("--up", choices=["y", "z"], default="y", help="the dataset's up axis")
    parser.add_argument("--w-label", type=float, default=1.0, help="label loss weight (0 turns it off)")
    parser.add_argument("--w-intr", type=float, default=10.0, help="size/shape pull for --mode soft")
    parser.add_argument("--no-transfer", action="store_true", help="skip the rigid Kabsch move between frames")
    parser.add_argument("--first-iterations", type=int, default=1000)
    parser.add_argument("--later-iterations", type=int, default=200)
    parser.add_argument("--start-from", default=None, help="a frame_00.npz from an earlier run, to share frame 0")
    parser.add_argument("--reference-from", default=None,
                        help="a finished run folder (e.g. outputs/duck_fly/c_none): fix size/shape to each "
                             "primitive's average over that run's frames instead of frame 0's")
    parser.add_argument("--checkpoint-folder", default="checkpoints/superflex")
    args = parser.parse_args()

    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    animal = os.path.splitext(os.path.basename(args.anime))[0]
    run_name = "c_" + args.mode
    if args.mode == "soft":
        run_name += f"_w{args.w_intr:g}"
    if args.w_label != 1.0:
        run_name += f"_label{args.w_label:g}"
    if args.no_transfer:
        run_name += "_notransfer"
    if args.later_iterations != 200:
        run_name += f"_it{args.later_iterations}"
    if args.reference_from:
        run_name += "_avgref"
    output_folder = os.path.join("outputs", animal, run_name)
    os.makedirs(output_folder, exist_ok=True)

    anime = read_anime(args.anime, up=args.up)
    faces = anime.faces
    print(f"{animal}: {anime.n_frames} frames, run '{run_name}', saving to {output_folder}")

    # The same 4096 surface points, tracked through every frame
    samples = sample_shared_surface(anime.frame(0), faces, device=device)
    surface_points = [samples.points(anime.frame(t), faces) for t in range(anime.n_frames)]
    norm = normalization_from(surface_points[0])     # frame 0's centre and scale, for every frame

    # ---- frame 0: fit everything --------------------------------------------------
    if args.start_from:
        handler = PredictionHandler.from_npz(args.start_from)
        first_iterations = 0                           # reuse that fit as it is
        print(f"Frame 0 loaded from {args.start_from}")
    else:
        handler = predict(load_model(args.checkpoint_folder, device), surface_points[0], device, animal)
        first_iterations = args.first_iterations
    handler = single_handler(handler, 0, surface_points[0], animal)

    volume, occupancy = volume_points(anime.frame(0), faces)
    opt = ConsistentSQOptimization(handler, surface_points[0], volume, occupancy, norm, device=device)
    run_stage(opt, ALL_PARAMETERS, first_iterations, tag="frame 00")
    labels = surface_labels(opt)                       # which primitive owns each tracked point
    reference_shape = opt.raw_intrinsics()              # frame 0's size/shape
    trainable, intrinsics = LATER_FRAMES[args.mode]

    if args.reference_from:
        # Each primitive's size/shape averaged over every frame of an earlier run
        handler = opt.update_handler(denormalize=True)
        earlier = [PredictionHandler.from_npz(f) for f in
                   sorted(glob.glob(os.path.join(args.reference_from, "frame_*.npz")))]
        if not earlier:
            raise FileNotFoundError(f"No frame_*.npz files in {args.reference_from}")
        average = single_handler(handler, 0, surface_points[0], animal)
        average.scale[0] = np.mean([np.array(h.scale[0]) for h in earlier], axis=0)
        average.exponents[0] = np.mean([np.array(h.exponents[0]) for h in earlier], axis=0)
        reference_shape = ConsistentSQOptimization(
            average, surface_points[0], volume, occupancy, norm, device=device).raw_intrinsics()
        print(f"Size/shape reference: average of {len(earlier)} frames from {args.reference_from}")

        # Refit frame 0 itself under the same constraint, so it matches the later frames
        opt = ConsistentSQOptimization(
            single_handler(average, 0, surface_points[0], animal), surface_points[0], volume, occupancy, norm,
            labels=labels if args.w_label > 0 else None, ref_intrinsics=reference_shape,
            intrinsics=intrinsics, w_label=args.w_label, w_intr=args.w_intr, device=device)
        run_stage(opt, trainable, args.later_iterations, tag="frame 00 (averaged reference)")

    rows, previous = [], None
    for frame in range(anime.n_frames):
        if frame > 0:
            # Start from the previous frame's primitives, moved rigidly with their own points
            handler = single_handler(handler, 0, surface_points[frame], animal)
            if not args.no_transfer:
                transfer_by_procrustes(handler, labels, surface_points[frame - 1], surface_points[frame])
            volume, occupancy = volume_points(anime.frame(frame), faces)
            opt = ConsistentSQOptimization(
                handler, surface_points[frame], volume, occupancy, norm,
                labels=labels if args.w_label > 0 else None, ref_intrinsics=reference_shape,
                intrinsics=intrinsics, w_label=args.w_label, w_intr=args.w_intr, device=device)
            run_stage(opt, trainable, args.later_iterations, tag=f"frame {frame:02d}")

        scores = evaluate(opt)
        handler = opt.update_handler(denormalize=True)
        handler.save_npz(os.path.join(output_folder, f"frame_{frame:02d}.npz"))
        handler.get_mesh(0, resolution=30).export(os.path.join(output_folder, f"frame_{frame:02d}.obj"))

        current = shape_summary(handler)
        row = {"frame": frame, "iou": round(scores["iou"], 4), "primitives": int(current["exists"].sum()),
               "label": round(scores.get("label", float("nan")), 4)}
        if previous is not None and np.array_equal(previous["exists"], current["exists"]):
            row["size_change_%"] = round(100 * float(np.mean(np.abs(current["scale"] - previous["scale"]) / previous["scale"])), 3)
            row["shape_change"] = round(float(np.mean(np.abs(current["exponents"] - previous["exponents"]))), 4)
            row["taper_change"] = round(float(np.mean(np.abs(current["tapering"] - previous["tapering"]))), 4)
            row["bend_change"] = round(float(np.mean(np.abs(current["bending"] - previous["bending"]))), 4)
        rows.append(row)
        previous = current
        print(f"Frame {frame:02d}: IoU {row['iou']:.3f}")

    columns = ["frame", "iou", "primitives", "label", "size_change_%", "shape_change", "taper_change", "bend_change"]
    with open(os.path.join(output_folder, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Mean IoU: {np.mean([r['iou'] for r in rows]):.3f}   results in {output_folder}/results.csv")


if __name__ == "__main__":
    main()
