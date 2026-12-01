"""Scoring a fitted animation against the DT4D ground truth.

Everything is measured in frame 0's normalised units, so numbers are comparable across
frames and across runs of the same animation. Fresh points are used throughout (not the
points the fit was made with).

Fit, per frame:
  chamfer_l1        mean distance between the primitive surface and the true surface, both ways
                    (100,000 fresh points on each)
  f_score           F-score at 1% of the normalised size: share of points within that distance, both ways
  iou               overlap of the primitives' volume with the true volume (fresh inside/outside points)
Consistency, per frame:
  label_stability   share of tracked surface points whose closest primitive is still the one
                    that owned them on frame 0
  rotation_jitter   how far each primitive's rotation between neighbouring frames differs from
                    the rigid rotation of its own points, in degrees (mean over primitives)
Summary: the mean over frames 1.., plus the worst frame for each score.
"""
import json
import os
from glob import glob

import numpy as np
import torch
import trimesh
from scipy.spatial import KDTree

from sfdt4d.consistent_old import ConsistentSQOptimization, PredictionHandler, kabsch
from sfdt4d.dt4d_old import read_anime, inside_outside_points, TrackedPoints

HIGHER_IS_BETTER = {"chamfer_l1": False, "f_score": True, "iou": True,
                    "label_stability": True, "rotation_jitter": False}
F_SCORE_DISTANCE = 0.01


def chamfer_and_f_score(true_points, fitted_points) -> dict:
    true_to_fitted, _ = KDTree(fitted_points).query(true_points)   # completeness
    fitted_to_true, _ = KDTree(true_points).query(fitted_points)   # accuracy
    precision = (fitted_to_true <= F_SCORE_DISTANCE).mean()
    recall = (true_to_fitted <= F_SCORE_DISTANCE).mean()
    return {"chamfer_l1": float(0.5 * (true_to_fitted.mean() + fitted_to_true.mean())),
            "f_score": float(2 * precision * recall / (precision + recall + 1e-6))}


def rotation_angle_degrees(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1.0, 1.0))))


@torch.no_grad()
def iou_and_stability(handler: PredictionHandler, surface_points, volume, occupancy, normalisation, labels,
                      device) -> dict:
    """IoU and label stability, using the optimiser's own signed distances."""
    optimiser = ConsistentSQOptimization(handler, surface_points, volume, occupancy, normalisation, device=device)
    distances = optimiser.sdf_batch(optimiser.points.transpose(1, 2).contiguous())[0]  # (primitives, points)
    distances[~optimiser.exist_mask[0]] = float("inf")
    n_volume = optimiser.M_points_iou
    fitted_inside = distances[:, :n_volume].min(0).values <= 0
    true_inside = optimiser.occupancies[0]
    iou = (fitted_inside & true_inside).sum() / (fitted_inside | true_inside).sum().clamp(min=1)
    closest = distances[:, n_volume:].argmin(0)
    owner = torch.as_tensor(labels, dtype=torch.long, device=closest.device)
    return {"iou": float(iou), "label_stability": float((closest == owner).float().mean())}


def rotation_jitter(previous: PredictionHandler, current: PredictionHandler, previous_points, current_points,
                    labels) -> float:
    """Mean over primitives of the angle between the primitive's rotation and its points' rotation."""
    angles = []
    exists = np.asarray(current.exist[0]).reshape(-1) > 0.5
    for primitive in np.flatnonzero(exists):
        own = np.flatnonzero(labels == primitive)
        if len(own) < 30:
            continue
        points_rotation, _, _ = kabsch(previous_points[own], current_points[own])
        primitive_rotation = current.rotation[0, primitive] @ previous.rotation[0, primitive].T
        angles.append(rotation_angle_degrees(primitive_rotation @ points_rotation.T))
    return float(np.mean(angles))


def summarise(per_frame: dict) -> dict:
    """Mean over frames 1.., plus the worst frame for each score."""
    summary = {}
    later = {frame: scores for frame, scores in per_frame.items() if frame != 0}
    for name, higher_is_better in HIGHER_IS_BETTER.items():
        values = {frame: scores[name] for frame, scores in later.items() if name in scores}
        if not values:
            continue
        worst = (min if higher_is_better else max)(values, key=values.get)
        summary[f"{name}_mean"] = float(np.mean(list(values.values())))
        summary[f"{name}_worst"] = float(values[worst])
        summary[f"{name}_worst_frame"] = int(worst)
    return summary


def evaluate_run(run_folder, device="cpu", mesh_resolution=100, true_samples=100_000, seal_voxels=3) -> dict:
    """Score a run_me.py results folder; writes metrics.json into it."""
    metadata = json.load(open(os.path.join(run_folder, "run_meta.json")))
    animation = read_anime(metadata["anime"])
    faces = animation.faces
    saved = np.load(os.path.join(run_folder, "samples.npz"))
    tracked_points = TrackedPoints(saved["face_idx"], saved["bary"])
    centre, size = np.asarray(metadata["norm_translation"], np.float32), np.float32(metadata["norm_scale"])
    normalisation = (centre, size)
    normalise = lambda points: (points - centre) / size
    labels = np.load(os.path.join(run_folder, "labels.npy"))
    paths = sorted(glob(os.path.join(run_folder, "frame_*.npz")))
    frames = [int(os.path.basename(path)[6:-4]) for path in paths]
    print(f"evaluating {run_folder}: {len(frames)} frames")

    per_frame, handlers, surface_points = {}, {}, {}
    for frame, path in zip(frames, paths):
        handler = PredictionHandler.from_npz(path)
        vertices = animation.frame(frame)
        points = tracked_points.points(vertices, faces)
        true_mesh = trimesh.Trimesh(vertices, faces, process=False)
        fitted_mesh = handler.get_mesh(0, resolution=mesh_resolution, colors=False)
        true_surface, _ = trimesh.sample.sample_surface(true_mesh, true_samples, seed=100_000 + frame)
        fitted_surface, _ = trimesh.sample.sample_surface(fitted_mesh, true_samples, seed=200_000 + frame)
        scores = chamfer_and_f_score(normalise(true_surface.astype(np.float64)),
                                     normalise(fitted_surface.astype(np.float64)))
        volume, occupancy = inside_outside_points(vertices, faces, seed=300_000 + frame, seal_voxels=seal_voxels)
        scores.update(iou_and_stability(handler, points, volume, occupancy, normalisation, labels, device))
        per_frame[frame], handlers[frame], surface_points[frame] = scores, handler, points
        print(f"  frame {frame:4d}: chamfer {scores['chamfer_l1']:.4f}  f-score {scores['f_score']:.3f}  "
              f"iou {scores['iou']:.3f}  stability {scores['label_stability']:.3f}")

    for previous, current in zip(frames[:-1], frames[1:]):
        per_frame[current]["rotation_jitter"] = rotation_jitter(
            handlers[previous], handlers[current], surface_points[previous], surface_points[current], labels)

    result = {"run": os.path.abspath(run_folder), "seal_voxels": seal_voxels, "summary": summarise(per_frame),
              "per_frame": per_frame}
    json.dump(result, open(os.path.join(run_folder, "metrics.json"), "w"), indent=2)
    print(f"  -> {os.path.join(run_folder, 'metrics.json')}")
    return result
