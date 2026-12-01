import numpy as np
import torch
import json
import os
from glob import glob
import random
import time


from superflex.optimization import SuperQOptimization
from superflex.utils.predictions_handler import PredictionHandler
from sfdt4d.metrics import evaluate_run
from sfdt4d.consistent import (ConsistentSQOptimization, PredictionHandler, load_model, get_predictions,
                               single_handler, run_stage, evaluate, surface_labels,
                               transfer_by_procrustes, POSE, DEFORMATION, SHAPE)
from sfdt4d.dt4d import read_anime, sample_tracked_points, inside_outside_points, normalisation_from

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
    handlers = []
    for path in sorted(glob(os.path.join(run_folder, "frame_*.npz"))):
        handlers.append(PredictionHandler.from_npz(path))
    output_dict = {}
    for key in ("scale", "exponents", "tapering"):
        output_dict[key] = np.mean([np.asarray(getattr(handler, key)[0]) for handler in handlers], axis=0)
    return output_dict


def save_frame(out_folder, frame, handler):
    handler.save_npz(os.path.join(out_folder, f"frame_{frame:04d}.npz"))

def fit_animation(animation, tracked_points, normalisation, out_folder, start_handler, shape_free,
                  averaged_shape=None, pose_anchor_weight=0.0):
    os.makedirs(out_folder, exist_ok=True)
    faces, start_time = animation.faces, time.time()
    
    #first frame
    vertices = animation.frame(0)
    surface_points = tracked_points.points(vertices, faces)

    #process points
    handler = single_handler(start_handler, 0, surface_points, "frame_0")
    if averaged_shape is not None:
        for key, value in averaged_shape.items():
            getattr(handler, key)[0] = value
    
    #fill out point cloud, mark each point as either inside or outside shape
    points, in_out = inside_outside_points(vertices, faces, seed=SEED, seal_voxels=SEAL_VOXELS)

    optimiser = ConsistentSQOptimization(handler, surface_points, points, in_out, normalisation, fix_shape=averaged_shape is not None, device=DEVICE)
    #run some optimization
    run_stage(optimiser, POSE + DEFORMATION + SHAPE, STEPS_FRAME_0, tag="frame 0")

    report = {0: evaluate(optimiser)}

    optimiser.update_handler()
    labels = surface_labels(optimiser)

    frame_0_shape = {
        "raw_scale": optimiser.raw_scale.detach().clone(),
        "raw_exponents": optimiser.raw_exponents.detach().clone()
    }

    save_frame(out_folder, 0, handler)
    np.save(os.path.join(out_folder, "labels.npy"), labels)
    print(f"frame 0: iou {report[0]['iou']:.3f}, {int((np.asarray(handler.exist[0]) > 0.5).sum())} primitives")

    #later frames
    frames = list(range(FRAME_STEP, animation.n_frames, FRAME_STEP))
    if frames and frames[-1] != animation.n_frames - 1:
        frames.append(animation.n_frames - 1)
    previous_points = surface_points
    for frame in frames:
        vertices = animation.frame(frame)
        surface_points = tracked_points.points(vertices, faces)
        handler = single_handler(handler, 0, surface_points, f"frame_{frame}")
        transfer_by_procrustes(handler, labels, previous_points, surface_points)
        points, in_out = inside_outside_points(vertices, faces, seed=SEED, seal_voxels=SEAL_VOXELS)
        optimiser = ConsistentSQOptimization(handler, surface_points, points, in_out, normalisation,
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

    #saving files
    np.savez(os.path.join(out_folder, "samples.npz"), face_idx=tracked_points.face_idx, bary=tracked_points.bary)    
    metadata = {
        "script": "run_me.py", "anime": os.path.abspath(ANIMATION_PATH),
        "seed": SEED,
        "norm_translation": np.asarray(normalisation[0]).tolist(), "norm_scale": float(normalisation[1]),
        "frames": [0] + frames, "shape_free": shape_free,
        "pose_anchor_weight": pose_anchor_weight, "volume": "nyana"
    }

    json.dump(metadata, open(os.path.join(out_folder, "run_meta.json"), "w"), indent=2)
    json.dump({"frames": report, "seconds_total": time.time() - start_time},
              open(os.path.join(out_folder, "report.json"), "w"), indent=2)
    print(f"done -> {out_folder}  ({time.time() - start_time:.0f}s)")

def set_seeds(s=42):
    np.random.seed(s)
    torch.manual_seed(s)
    random.seed(s)


def main(argv=None):

    set_seeds(SEED)

    anime_file = read_anime(ANIMATION_PATH)
    tracked_points = sample_tracked_points(anime_file.frame(0), anime_file.faces, device = DEVICE, seed = SEED)
    first_points = tracked_points.points(anime_file.frame(0), anime_file.faces)
    norm_center = normalisation_from(first_points)
    primitive_translated_to_input = get_predictions(load_model(CHECKPOINT_FOLDER, DEVICE), first_points, DEVICE)


    #now run with avg
    free_average_output_directory = os.path.join(OUT_FOLDER, "shape_free")
    #get averages
    fit_animation(anime_file, tracked_points, norm_center, free_average_output_directory, primitive_translated_to_input, shape_free=True)

    torch._dynamo.reset() # Added to make second pass run in a separate process (avoids using the cache from the first pass)

    set_seeds(SEED)

    start = PredictionHandler.from_npz(os.path.join(free_average_output_directory, "frame_0000.npz"))
    #run with averaged shapes
    averaged = average_shape(free_average_output_directory)
    fit_animation(anime_file, tracked_points, norm_center, OUT_FOLDER, start, shape_free=False,
                      averaged_shape=averaged, pose_anchor_weight=POSE_ANCHOR_WEIGHT)

    evaluate_run(OUT_FOLDER, device=DEVICE, seal_voxels=SEAL_VOXELS)

if __name__ == "__main__":
    main()
