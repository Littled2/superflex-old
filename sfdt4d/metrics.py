"""Held-out evaluation of a run_dt4d.py results folder against DT4D ground truth.

Everything is measured in X's normalised units (centre/scale from the reference
frame's 4096 surface points, see dt4d.normalization_from), so numbers are
comparable across frames and across runs of the same sequence.

Per frame:
  fit         chamfer_l1, f1 / f2 (F-score at 1% / 2%), normals: primitive mesh vs
              100k fresh GT surface samples (not the 4096 points that were fitted).
              Same definitions as superflex/utils/evaluation.py:get_outdict.
              iou: sharp volumetric IoU on fresh volume points (voxel-filled GT).
  consistency label_stability: share of the shared surface points whose nearest
              primitive is still their owner on X (labels.npy).
              own_residual: mean |SDF| of points to their own primitive;
              worst_prim_residual: the same for the worst primitive.
  motion      jitter_trans / jitter_rot_deg: how far each primitive's frame-to-frame
              motion is from the rigid (Kabsch) motion of its own points.
              Mean over primitives, plus the max.
  deformation taper_abs, bend_abs (curvature in normalised units), and
              taper_accel / bend_accel: |second difference over time|.

Baselines with no slot correspondence (--independent) get fit metrics only.
"""
import csv
import json
import os
import re
from glob import glob

import numpy as np
import torch
import trimesh
from scipy.spatial import KDTree

from sfdt4d.dt4d import read_anime, sample_shared_surface, volume_points, normalization_from, SurfaceSamples
from sfdt4d.consistent import PredictionHandler, kabsch
from sfdt4d.rejected import ExperimentSQOptimization  # handles runs with taper/bending off

# metric -> True if larger is better (used for "worst frame" in the summary)
HIGHER_IS_BETTER = {"chamfer_l1": False, "f1": True, "f2": True, "normals": True, "iou": True,
                    "label_stability": True, "own_residual": False, "worst_prim_residual": False,
                    "jitter_trans": False, "jitter_rot_deg": False, "jitter_trans_max": False,
                    "jitter_rot_deg_max": False, "taper_abs": None, "bend_abs": None,
                    "taper_accel": False, "bend_accel": False, "n_primitives": None}


# ------------------------------------------------------------- geometry ---

def chamfer_fscore(gt_pts, gt_n, pred_pts, pred_n, taus=(0.01, 0.02)) -> dict:
    """Chamfer-L1 (0.5 * (completeness + accuracy)), F-scores and normal consistency."""
    comp, ci = KDTree(pred_pts).query(gt_pts)   # GT -> prediction
    acc, ai = KDTree(gt_pts).query(pred_pts)    # prediction -> GT
    unit = lambda n: n / np.clip(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12, None)
    gt_n, pred_n = unit(gt_n), unit(pred_n)
    n_comp = np.abs((gt_n * pred_n[ci]).sum(-1)).mean()
    n_acc = np.abs((pred_n * gt_n[ai]).sum(-1)).mean()
    out = {"chamfer_l1": float(0.5 * (comp.mean() + acc.mean())), "normals": float(0.5 * (n_comp + n_acc))}
    for i, tau in enumerate(taus, 1):
        p, r = (acc <= tau).mean(), (comp <= tau).mean()
        out[f"f{i}"] = float(2 * p * r / (p + r + 1e-6))
    return out


def sample_with_normals(mesh: trimesh.Trimesh, n: int, seed: int):
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return pts.astype(np.float64), mesh.face_normals[fidx]


def rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


# ------------------------------------------------------------ SDF-based ---

@torch.no_grad()
def sdf_metrics(h: PredictionHandler, surf_pts, vol_pts, occ, norm, labels, device) -> dict:
    """Sharp IoU, label stability and ownership residuals with the optimiser's own SDF."""
    taper_on = np.any(np.asarray(h.tapering) != 0)
    bend_on = np.any(np.asarray(h.bending) != 0)
    opt = ExperimentSQOptimization(h, surf_pts, vol_pts, occ, norm, device=device,
                                   taper_mode="on" if taper_on else "off",
                                   bend_mode="full" if bend_on else "off")
    sdf = opt.sdf_batch(opt.points.transpose(1, 2).contiguous())[0]  # (N, M)
    sdf[~opt.exist_mask[0]] = float("inf")
    M = opt.M_points_iou
    pred_occ = sdf[:, :M].min(0).values <= 0
    gt_occ = opt.occupancies[0]
    out = {"iou": float((pred_occ & gt_occ).sum() / (pred_occ | gt_occ).sum().clamp(min=1))}
    if labels is not None:
        s = sdf[:, M:]                                          # (N, 4096)
        lab = torch.as_tensor(labels, dtype=torch.long, device=s.device)
        out["label_stability"] = float((s.argmin(0) == lab).float().mean())
        own = s.gather(0, lab.view(1, -1)).squeeze(0).abs()
        out["own_residual"] = float(own.mean())
        per = [float(own[lab == k].mean()) for k in torch.unique(lab)]
        out["worst_prim_residual"] = max(per)
    return out


# ------------------------------------------------------------------ run ---

def _load_run(run_dir, anime_path, up, ref, seed, device):
    meta_path = os.path.join(run_dir, "run_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    anime_path = anime_path or meta.get("anime")
    if anime_path is None or not os.path.exists(anime_path):
        raise FileNotFoundError(f"need the .anime file for {run_dir} (pass --anime)")
    up = up or meta.get("up", "y")
    ref = meta.get("ref", 0) if ref is None else ref
    seed = meta.get("seed", 0) if seed is None else seed
    anime = read_anime(anime_path, up=up)
    vX = anime.frame(ref)
    s_path = os.path.join(run_dir, "samples.npz")
    if os.path.exists(s_path):
        s = np.load(s_path)
        samples = SurfaceSamples(s["face_idx"], s["bary"])
    else:  # older runs: re-create with the same seed (FPS tie-breaks may differ slightly by device)
        print("  no samples.npz: re-sampling shared points with the run's seed")
        samples = sample_shared_surface(vX, anime.faces, device=device, seed=seed)
    if "norm_scale" in meta:
        norm = (np.asarray(meta["norm_translation"], np.float32), np.float32(meta["norm_scale"]))
    else:
        norm = normalization_from(samples.points(vX, anime.faces))
    labels = None
    lab_path = os.path.join(run_dir, "labels.npy")
    if not meta.get("independent", False) and os.path.exists(lab_path):
        labels = np.load(lab_path)
    return anime, samples, norm, labels, ref, meta


@torch.no_grad()
def labels_from_frame(h: PredictionHandler, surf_pts, vol_pts, occ, norm, device) -> np.ndarray:
    """Owner of each shared surface point = existing primitive with the lowest SDF.
    Same rule as consistent.surface_labels(); used for runs that did not save labels.npy
    (other methods), so stability and jitter are defined the same way for every run."""
    taper_on = np.any(np.asarray(h.tapering) != 0)
    bend_on = np.any(np.asarray(h.bending) != 0)
    opt = ExperimentSQOptimization(h, surf_pts, vol_pts, occ, norm, device=device,
                                   taper_mode="on" if taper_on else "off",
                                   bend_mode="full" if bend_on else "off")
    s = opt.surface_sdfs()[0]
    s[~opt.exist_mask[0]] = float("inf")
    return s.argmin(0).cpu().numpy()


def frame_files(run_dir):
    """frame_<digits>.npz in any width (ours: 4 digits, Nyana's frame-by-frame runs: 2)."""
    out = []
    for f in glob(os.path.join(run_dir, "frame_*.npz")):
        m = re.fullmatch(r"frame_(\d+)\.npz", os.path.basename(f))
        if m:
            out.append((int(m.group(1)), f))
    return sorted(out)


def evaluate_run(run_dir, anime_path=None, up=None, ref=None, seed=None, device="cpu",
                 mesh_res=100, n_gt=100_000, write=True, seal=0, tag="") -> dict:
    """seal > 0 uses the sealed occupancy for the IoU (see dt4d.volume_points).
    tag writes metrics_<tag>.json / .csv instead of metrics.json, so re-scoring never
    overwrites a run's original metrics."""
    anime, samples, norm, labels, ref, meta = _load_run(run_dir, anime_path, up, ref, seed, device)
    faces, (nt, ns) = anime.faces, norm
    to_norm = lambda p: (p - nt) / ns
    ff = frame_files(run_dir)
    if not ff:
        raise FileNotFoundError(f"no frame_<n>.npz in {run_dir}")
    frames, files = [t for t, _ in ff], [f for _, f in ff]
    labels_source = "labels.npy" if labels is not None else None
    if labels is None and not meta.get("independent", False):
        h0 = PredictionHandler.from_npz(files[frames.index(ref)] if ref in frames else files[0])
        t0 = ref if ref in frames else frames[0]
        v0 = anime.frame(t0)
        vol0, occ0 = volume_points(v0, faces, seed=300_000 + t0, seal=seal)
        labels = labels_from_frame(h0, samples.points(v0, faces), vol0, occ0, norm, device)
        labels_source = f"derived from frame {t0}"
    print(f"evaluating {run_dir}: {len(frames)} frames, labels: {labels_source or 'none'}, seal={seal}")

    per, handlers, shared = {}, {}, {}
    for t, f in zip(frames, files):
        h = PredictionHandler.from_npz(f)
        v = anime.frame(t)
        pts = samples.points(v, faces)
        exist = np.asarray(h.exist[0]).reshape(-1) > 0.5
        gt = trimesh.Trimesh(v, faces, process=False)
        g_p, g_n = sample_with_normals(gt, n_gt, seed=100_000 + t)
        p_p, p_n = sample_with_normals(h.get_mesh(0, resolution=mesh_res, colors=False), n_gt, seed=200_000 + t)
        m = chamfer_fscore(to_norm(g_p), g_n, to_norm(p_p), p_n)
        vol, occ = volume_points(v, faces, seed=300_000 + t, seal=seal)  # held out: fitting used seed+t
        m.update(sdf_metrics(h, pts, vol, occ, norm, labels, device))
        m["n_primitives"] = int(exist.sum())
        m["taper_abs"] = float(np.abs(h.tapering[0][exist]).mean())
        m["bend_abs"] = float(np.abs(h.bending[0][exist][:, 0::2] * ns).mean())
        per[t], handlers[t], shared[t] = m, h, pts
        print(f"  frame {t:4d}: CD {m['chamfer_l1']:.4f}  F1 {m['f1']:.3f}  IoU {m['iou']:.3f}"
              + (f"  stab {m['label_stability']:.3f}" if "label_stability" in m else ""))

    order = sorted(frames)
    if labels is not None:
        for ta, tb in zip(order[:-1], order[1:]):  # motion consistency between neighbouring frames
            ha, hb = handlers[ta], handlers[tb]
            tr, rot = [], []
            both = (np.asarray(ha.exist[0]).reshape(-1) > 0.5) & (np.asarray(hb.exist[0]).reshape(-1) > 0.5)
            for k in np.flatnonzero(both):
                sel = np.flatnonzero(labels == k)
                if len(sel) < 30:
                    continue
                R, t, _ = kabsch(shared[ta][sel], shared[tb][sel])
                pred_c = R @ ha.translation[0, k] + t
                tr.append(np.linalg.norm(hb.translation[0, k] - pred_c) / ns)
                rot.append(rotation_angle_deg(hb.rotation[0, k] @ ha.rotation[0, k].T @ R.T))
            if tr:
                per[tb].update(jitter_trans=float(np.mean(tr)), jitter_trans_max=float(np.max(tr)),
                               jitter_rot_deg=float(np.mean(rot)), jitter_rot_deg_max=float(np.max(rot)))
        # deformation acceleration (only meaningful when the slots correspond)
        for i in range(1, len(order) - 1):
            hs = [handlers[order[j]] for j in (i - 1, i, i + 1)]
            ex = np.all([np.asarray(h.exist[0]).reshape(-1) > 0.5 for h in hs], axis=0)
            tap = [h.tapering[0][ex] for h in hs]
            ben = [h.bending[0][ex][:, 0::2] * ns for h in hs]
            per[order[i]]["taper_accel"] = float(np.abs(tap[2] - 2 * tap[1] + tap[0]).mean())
            per[order[i]]["bend_accel"] = float(np.abs(ben[2] - 2 * ben[1] + ben[0]).mean())

    summary = summarise(per, ref)
    result = {"run": os.path.abspath(run_dir), "ref": ref, "norm_scale": float(ns), "mesh_res": mesh_res,
              "n_gt": n_gt, "seal": seal, "labels": labels_source, "summary": summary,
              "per_frame": {int(t): per[t] for t in order}}
    if write:
        stem = "metrics" + (f"_{tag}" if tag else "")
        with open(os.path.join(run_dir, stem + ".json"), "w") as f:
            json.dump(result, f, indent=2)
        keys = sorted({k for m in per.values() for k in m})
        with open(os.path.join(run_dir, stem + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame"] + keys)
            for t in order:
                w.writerow([t] + [per[t].get(k, "") for k in keys])
        print(f"  -> {os.path.join(run_dir, stem + '.json')}")
    return result


def summarise(per: dict, ref: int) -> dict:
    """Mean over the frames after X, plus the worst frame for each metric."""
    out = {}
    later = {t: m for t, m in per.items() if t != ref}
    for k in sorted({k for m in later.values() for k in m}):
        vals = {t: m[k] for t, m in later.items() if k in m}
        if not vals:
            continue
        out[f"{k}_mean"] = float(np.mean(list(vals.values())))
        better_high = HIGHER_IS_BETTER.get(k)
        if better_high is not None:
            t_worst = (min if better_high else max)(vals, key=vals.get)
            out[f"{k}_worst"] = float(vals[t_worst])
            out[f"{k}_worst_frame"] = int(t_worst)
    if ref in per:
        for k in ("chamfer_l1", "f1", "iou"):
            out[f"{k}_ref"] = per[ref][k]
    return out
