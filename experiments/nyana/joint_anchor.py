"""
Joint fit + pose anchor + optional warm start (our extension of Nyana's temporal_optimization.py,
which is unchanged next to this file). Additions are marked "# ADDED".

Joint space-time SuperFlex fit for a DeformingThings4D .anime sequence.

One set of superquadrics is fitted to every frame at once:
  * shape (scale, exponents, tapering) is SHARED across all frames,
  * pose (rotation, translation) and bending are PER FRAME,
  * temporal smoothness is penalised on pose and bending,
  * surface samples are tied to the mesh (face + barycentric coords chosen on
    frame 0), so the same physical point is used in every frame, and an
    assignment loss keeps each point on the primitive it belonged to at frame 0.

Pipeline:
  1. SuperFlex network predicts primitives on frame 0.
  2. Stage 1: refine those primitives on frame 0 alone.
  3. Label every mesh vertex with its frame-0 primitive; initialise each
     primitive's pose in every frame by a rigid (Kabsch) fit of its vertices.
  4. Stage 2: joint optimisation over all frames (random frame mini-batches).
  5. Export per-frame meshes/npz, a sequence.npz with all parameters,
     ground-truth meshes and metrics.json.

Example:
  python temporal_optimization.py \
      --anime /path/to/DeformingThings4D/animals/bear-short/bear-short.anime \
      --out results/bear-short
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from omegaconf import OmegaConf
from tqdm import tqdm

from superflex.utils.predictions_handler import PredictionHandler, extend_dict
from superflex.utils.safe_operations import safe_mul, safe_pow
from superflex.utils.transforms import mat2quat, quat2mat

MIN_S, MIN_E, MAX_E = 1e-3, 0.1, 1.9
TRUNCATION = 0.05


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_anime(path):
    """Return vertices (F, V, 3) and faces (T, 3) of a DeformingThings4D .anime file."""
    if os.path.isdir(path):
        cands = [f for f in os.listdir(path) if f.endswith(".anime")]
        if not cands:
            raise FileNotFoundError(f"No .anime file in {path}")
        path = os.path.join(path, cands[0])
    with open(path, "rb") as f:
        nf, nv, nt = np.fromfile(f, np.int32, 3)
        v0 = np.fromfile(f, np.float32, nv * 3).reshape(nv, 3)
        faces = np.fromfile(f, np.int32, nt * 3).reshape(nt, 3)
        offs = np.fromfile(f, np.float32, (nf - 1) * nv * 3).reshape(nf - 1, nv, 3)
    verts = np.concatenate([v0[None], v0[None] + offs], axis=0)
    return verts, faces, path


def sample_correspondences(verts0, faces, n_candidates, n_points, rng, device):
    """Area-weighted surface samples on frame 0, kept as (face, barycentric) so they
    can be re-evaluated on any frame. Farthest point sampling picks n_points."""
    tri = verts0[faces]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    face_idx = rng.choice(len(faces), n_candidates, p=areas / areas.sum())
    r1, r2 = np.sqrt(rng.random(n_candidates)), rng.random(n_candidates)
    bary = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1).astype(np.float32)

    pts = torch.from_numpy((tri[face_idx] * bary[..., None]).sum(1)).float().to(device)
    sel = torch.empty(n_points, dtype=torch.long, device=device)
    dist = torch.full((n_candidates,), float("inf"), device=device)
    far = int(rng.integers(n_candidates))
    for i in range(n_points):
        sel[i] = far
        dist = torch.minimum(dist, ((pts - pts[far]) ** 2).sum(1))
        far = int(torch.argmax(dist))
    sel = sel.cpu().numpy()
    return face_idx[sel], bary[sel]


def surface_points(verts, faces, face_idx, bary):
    return (verts[faces[face_idx]] * bary[..., None]).sum(1).astype(np.float32)


def volume_points(verts, faces, n_vol, rng):
    """Uniform points in a padded cube around the frame + voxel-based occupancy
    (same recipe as anime_optimization.py)."""
    mesh = trimesh.Trimesh(verts, faces, process=False)
    center, extent = mesh.bounding_box.centroid, np.max(mesh.extents)
    half = extent * 1.1 / 2
    pts = rng.uniform(center - half, center + half, (n_vol, 3))
    vox = mesh.voxelized(pitch=extent * 1.1 / 100).fill()
    return pts.astype(np.float32), vox.is_filled(pts)


# ----------------------------------------------------------------------------
# Superquadric SDF (ported from superflex/optimization.py, batched over frames)
# ----------------------------------------------------------------------------
def _inverse_bending_axis(x, y, z, kb, alpha, axis):
    if axis == "z":
        u, v, w = x, y, z
    elif axis == "x":
        u, v, w = y, z, x
    else:
        u, v, w = z, x, y
    inv_kb = 1.0 / (kb + 1e-6)
    R = torch.sqrt(u ** 2 + v ** 2) * torch.cos(alpha - torch.atan2(v, u))
    gamma = torch.atan2(w, inv_kb - R)
    r = inv_kb - torch.sqrt(w ** 2 + (inv_kb - R) ** 2)
    u = u - (R - r) * torch.cos(alpha)
    v = v - (R - r) * torch.sin(alpha)
    w = inv_kb * gamma
    if axis == "z":
        return u, v, w
    if axis == "x":
        return w, u, v
    return v, w, u


def superquadric_sdf(points, s, e, R, t, tap, kb, alpha):
    """points (B, M, 3); params broadcastable to (B, N, ...). Returns (B, N, M)."""
    p = points.transpose(1, 2).unsqueeze(1)                   # (B,1,3,M)
    X = torch.matmul(R.transpose(-2, -1), p - t.unsqueeze(-1))  # (B,N,3,M)
    eps = 1e-6
    sgn = lambda a: torch.where(a > 0, 1.0, -1.0) * torch.clamp(a.abs(), min=eps)
    x, y, z = sgn(X[:, :, 0]), sgn(X[:, :, 1]), sgn(X[:, :, 2])
    r0 = torch.sqrt(x ** 2 + y ** 2 + z ** 2)

    for i, ax in enumerate(("z", "x", "y")):
        x, y, z = _inverse_bending_axis(x, y, z, kb[..., i:i + 1], alpha[..., i:i + 1], ax)

    sx, sy, sz = s[..., 0:1], s[..., 1:2], s[..., 2:3]
    fx = sgn(safe_mul(tap[..., 0:1] / sz, z) + 1)
    fy = sgn(safe_mul(tap[..., 1:2] / sz, z) + 1)
    x, y = x / fx, y / fy

    e1, e2 = e[..., 0:1], e[..., 1:2]
    t1 = safe_pow(safe_pow(x / sx, 2), 1 / e2)
    t2 = safe_pow(safe_pow(y / sy, 2), 1 / e2)
    t3 = safe_pow(safe_pow(z / sz, 2), 1 / e1)
    f = safe_pow(safe_pow(t1 + t2, e2 / e1) + t3, -e1 / 2)
    sdf = safe_mul(r0, 1 - f)
    floor = r0 - torch.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
    return torch.maximum(sdf, floor)


def min_radius(s, tap):
    sx = s[..., 0:1] * (1 + tap[..., 0:1].abs())
    sy = s[..., 1:2] * (1 + tap[..., 1:2].abs())
    sz = s[..., 2:3]
    thick = torch.cat([torch.maximum(sy, sz), torch.maximum(sx, sz), torch.maximum(sx, sy)], -1)
    mr = torch.maximum(thick, torch.cat([sx, sy, sz], -1) / torch.pi)
    return torch.cat([mr[..., 2:3], mr[..., 0:1], mr[..., 1:2]], -1)  # (z, x, y) order


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class TemporalSuperQ(nn.Module):
    def __init__(self, init, exist, T):
        """init: dict of frame-0 params in normalised space (numpy, N primitives)."""
        super().__init__()
        f = lambda a: torch.as_tensor(a, dtype=torch.float32)
        s, e, R, t = f(init["scale"]), f(init["exponents"]), f(init["rotation"]), f(init["translation"])
        tap, kb, alpha = f(init["tapering"]), f(init["kb"]), f(init["alpha"])
        s[~torch.as_tensor(exist)] = 0.1

        raw_tap = torch.atanh(tap.clamp(-0.9999, 0.9999))
        if torch.count_nonzero(tap) == 0:
            raw_tap = torch.full_like(tap, 1e-4)
        if torch.count_nonzero(kb) == 0:
            raw_k = torch.logit(torch.full_like(kb, 1e-3))
            alpha = torch.zeros_like(alpha)
        else:
            raw_k = torch.logit((kb * min_radius(s, torch.tanh(raw_tap))).clamp(1e-6, 1 - 1e-6))
        raw_a = torch.stack([torch.sin(alpha), torch.cos(alpha)], -1).flatten(-2)
        raw_bend = torch.cat([raw_k, raw_a], -1)

        # shared shape (1, N, .)
        self.raw_scale = nn.Parameter(torch.log((s - MIN_S).clamp(min=1e-6))[None])
        e = e.clamp(MIN_E + 1e-4, MAX_E - 1e-4)
        self.raw_exponents = nn.Parameter(torch.logit((e - MIN_E) / (MAX_E - MIN_E))[None])
        self.raw_tapering = nn.Parameter(raw_tap[None])
        # per frame (T, N, .)
        self.raw_rotation = nn.Parameter(mat2quat(R)[None].repeat(T, 1, 1))
        self.translation = nn.Parameter(t[None].repeat(T, 1, 1))
        self.raw_bending = nn.Parameter(raw_bend[None].repeat(T, 1, 1))

    def scale(self):
        return torch.exp(self.raw_scale) + MIN_S

    def exponents(self):
        return torch.sigmoid(self.raw_exponents) * (MAX_E - MIN_E) + MIN_E

    def tapering(self):
        return torch.tanh(self.raw_tapering)

    def rotation(self, idx=slice(None)):
        return quat2mat(self.raw_rotation[idx])

    def bending(self, idx=slice(None)):
        raw = self.raw_bending[idx]
        kb = torch.sigmoid(raw[..., :3]) / min_radius(self.scale(), self.tapering())
        a = raw[..., 3:].reshape(*raw.shape[:-1], 3, 2)
        return kb, torch.atan2(a[..., 0], a[..., 1])

    def per_primitive_sdf(self, points, idx):
        kb, alpha = self.bending(idx)
        return superquadric_sdf(points, self.scale(), self.exponents(), self.rotation(idx),
                                self.translation[idx], self.tapering(), kb, alpha)

    def poles(self, idx):
        s, tap = self.scale(), self.tapering()
        sx, sy, sz = s[..., 0] * (1 + tap[..., 0].abs()), s[..., 1] * (1 + tap[..., 1].abs()), s[..., 2]
        z = torch.zeros_like(sx)
        local = torch.stack([torch.stack(v, -1) for v in (
            (sx, z, z), (-sx, z, z), (z, sy, z), (z, -sy, z), (z, z, sz), (z, z, -sz))], 2)  # (1,N,6,3)
        R = self.rotation(idx)
        return torch.matmul(R.unsqueeze(2), local.unsqueeze(-1)).squeeze(-1) + self.translation[idx].unsqueeze(2)

    def param_groups(self, shape_lr_mult=1.0):
        lrs = {"raw_scale": 2e-2 * shape_lr_mult, "raw_exponents": 1e-2 * shape_lr_mult,
               "raw_tapering": 7e-3 * shape_lr_mult, "raw_bending": 6e-3}
        return [{"params": [p], "lr": lrs.get(n, 2e-3)} for n, p in self.named_parameters()]


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------
def data_losses(model, data, idx, exist, labels0=None, tau_assign=0.02):
    pts = data["points"][idx]
    sd = model.per_primitive_sdf(pts, idx)                       # (B,N,M)
    ex = exist[None, :, None]
    sd_m = torch.where(ex, sd, torch.full_like(sd, float("inf")))
    min_sdf = -0.01 * torch.logsumexp(-sd_m / 0.01, dim=1)       # soft union

    Miou = data["occ"].shape[1]
    pred_occ = torch.sigmoid(-min_sdf[:, :Miou] / 1e-3)
    gt = data["occ"][idx].float()
    inter = (pred_occ * gt).sum(1)
    iou = inter / (pred_occ + gt - pred_occ * gt).sum(1).clamp(min=1.0)

    surf = TRUNCATION * torch.tanh(min_sdf[:, Miou:] / TRUNCATION)
    L_sdf = 16 * F.leaky_relu(surf).abs().mean(1)

    poles = model.poles(idx)
    bmin, bmax = data["bbox_min"][idx], data["bbox_max"][idx]
    viol = F.relu(bmin - poles) + F.relu(poles - bmax)
    L_bbox = (viol.norm(dim=-1) * exist[None, :, None]).sum(2).mean(1)

    overlap = F.relu(torch.sigmoid(-(sd_m + TRUNCATION) / 1e-3).sum(1) - 1)
    L_over = 0.1 * overlap.mean(1)

    out = {"iou": iou, "sdf": L_sdf, "bbox": L_bbox, "overlap": L_over}
    loss = (-torch.log(iou) + L_sdf + L_bbox + L_over).mean()

    if labels0 is not None:
        logits = -sd[:, :, Miou:] / tau_assign
        logits = torch.where(ex, logits, torch.full_like(logits, -1e4))
        out["assign"] = F.cross_entropy(logits, labels0[None].expand(pts.shape[0], -1))
    return loss, out, sd


def smoothness(model, exist, centers):
    """Velocity / acceleration penalties on pose and bending (existing primitives only)."""
    m = exist[None, :, None].float()
    tw = model.translation + centers[:, None, :]           # undo per-frame centring
    R = model.rotation().flatten(-2)
    raw = model.raw_bending
    bend = torch.cat([torch.sigmoid(raw[..., :3]),
                      F.normalize(raw[..., 3:].reshape(*raw.shape[:-1], 3, 2), dim=-1).flatten(-2)], -1)
    feats = torch.cat([tw, 0.1 * R, 0.1 * bend], -1)       # rotation/bending are O(1); translation O(0.1)
    if feats.shape[0] < 3:
        return feats.sum() * 0, feats.sum() * 0
    vel = ((feats[1:] - feats[:-1]) ** 2 * m).sum(-1).mean()
    acc = ((feats[2:] - 2 * feats[1:-1] + feats[:-2]) ** 2 * m).sum(-1).mean()
    return vel, acc


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def predict_frame0(points_world, ckpt_dir, ckpt_file, device):
    from superflex.superflex import SuperFlex  # ADDED: lazy import
    cfg = OmegaConf.load(os.path.join(ckpt_dir, "config.yaml"))
    model = SuperFlex(cfg.superflex).to(device)
    ckpt = torch.load(os.path.join(ckpt_dir, ckpt_file), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    c = points_world.mean(0)
    sc = max(2 * np.abs(points_world - c).max(), 1e-4)
    x = torch.from_numpy((points_world - c) / sc).float()[None].to(device)
    with torch.no_grad():
        out = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in model(x).items()}
    out = extend_dict(out)
    ben = out["bending"][0].numpy()
    return {  # world space
        "scale": out["scale"][0].numpy() * sc,
        "translation": out["trans"][0].numpy() * sc + c,
        "rotation": out["rotate"][0].numpy(),
        "exponents": out["shape"][0].numpy(),
        "tapering": out["tapering"][0].numpy(),
        "kb": ben[..., 0::2] / sc,
        "alpha": ben[..., 1::2],
        "exist": out["exist"][0].numpy().reshape(-1) > 0.5,
    }


def kabsch(X, Y):
    """Batched rigid fit Y ~ R X + t. X, Y: (B, n, 3) float64. Returns R (B,3,3), t (B,3)."""
    mx, my = X.mean(1, keepdim=True), Y.mean(1, keepdim=True)
    H = (X - mx).transpose(1, 2) @ (Y - my)
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.linalg.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
    return R, (my - (R @ mx.transpose(1, 2)).transpose(1, 2)).squeeze(1)


def run_stage(model, data, exist, frames_per_step, iters, opt, desc, labels0=None, centers=None,
              w_assign=0.0, w_vel=0.0, w_acc=0.0, frame_pool=None, seed=0,
              anchor=None, w_anchor=0.0):  # ADDED: anchor = (R0 (T,N,3,3), t0 (T,N,3)) per-frame Kabsch poses
    g = torch.Generator().manual_seed(seed)
    pool = torch.arange(data["points"].shape[0]) if frame_pool is None else torch.as_tensor(frame_pool)
    best, best_state = float("inf"), None
    pbar = tqdm(range(iters), desc=desc)
    for it in pbar:
        idx = pool[torch.randperm(len(pool), generator=g)[:frames_per_step]].sort().values
        opt.zero_grad()
        loss, out, _ = data_losses(model, data, idx, exist, labels0 if w_assign > 0 else None)
        total = loss
        if w_assign > 0:
            total = total + w_assign * out["assign"]
        if (w_vel > 0 or w_acc > 0) and centers is not None:
            vel, acc = smoothness(model, exist, centers)
            total = total + w_vel * vel + w_acc * acc
        if w_anchor > 0 and anchor is not None:  # ADDED: pose anchor, as in our frame-by-frame method
            R0, t0 = anchor
            m = exist[None, :].float()
            d = ((model.translation[idx] - t0[idx]) ** 2).sum(-1) + ((model.rotation(idx) - R0[idx]) ** 2).sum((-1, -2))
            out["anchor"] = (d * m).sum() / (m.sum() * len(idx)).clamp(min=1)
            total = total + w_anchor * out["anchor"]
        if torch.isnan(total):
            raise RuntimeError("NaN loss")
        total.backward()
        opt.step()
        # "best" is only meaningful when every step sees the same frames
        if len(pool) <= frames_per_step and total.item() < best:
            best = total.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        post = {"IoU": f"{out['iou'].mean().item():.3f}", "loss": f"{total.item():.4f}"}
        if "assign" in out:
            post["asg"] = f"{out['assign'].item():.3f}"
        pbar.set_postfix(post)
    return best_state if best_state is not None else model.state_dict()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anime", required=True, help=".anime file or the folder containing it")
    ap.add_argument("--out", default=None, help="output dir (default results/<sequence name>)")
    ap.add_argument("--ckpt-dir", default="checkpoints/superflex")
    ap.add_argument("--ckpt-file", default="ckpt.pt")
    ap.add_argument("--stride", type=int, default=1, help="use every k-th frame")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--n-surf", type=int, default=4096)
    ap.add_argument("--n-vol", type=int, default=20000)
    ap.add_argument("--stage1-iters", type=int, default=1000)
    ap.add_argument("--stage2-iters", type=int, default=2000)
    ap.add_argument("--frames-per-step", type=int, default=8)
    ap.add_argument("--w-assign", type=float, default=0.1)
    ap.add_argument("--w-vel", type=float, default=0.0, help="penalises motion itself; keep 0 unless static")
    ap.add_argument("--w-acc", type=float, default=10.0, help="penalises jitter (100 over-damped a fast toy hinge)")
    ap.add_argument("--w-anchor", type=float, default=0.0,  # ADDED
                    help="pull each primitive's per-frame pose towards the rigid (Kabsch) motion of its frame-0 points")
    ap.add_argument("--warm-start", default=None,  # ADDED
                    help="results folder of a frame-by-frame run on the same sequence (frame_<n>.npz for every frame): "
                         "start from its primitives (shape = average over its frames) instead of the network")
    ap.add_argument("--shape-lr-mult", type=float, default=0.5, help="shape LR multiplier in stage 2")
    ap.add_argument("--mesh-res", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = args.device
    t_start = time.time()

    # ---------------- data ----------------
    verts_all, faces, anime_path = load_anime(args.anime)
    name = os.path.splitext(os.path.basename(anime_path))[0]
    out_dir = args.out or os.path.join("results", name)
    os.makedirs(out_dir, exist_ok=True)
    frame_ids = list(range(0, len(verts_all), args.stride))[: args.max_frames]
    verts = verts_all[frame_ids]
    T = len(frame_ids)
    print(f"{name}: {len(verts_all)} frames in file, using {T}; {verts.shape[1]} verts, {len(faces)} faces")

    face_idx, bary = sample_correspondences(verts[0], faces, 30000, args.n_surf, rng, dev)
    surf_w = np.stack([surface_points(v, faces, face_idx, bary) for v in verts])        # (T,S,3)
    vols, occs = zip(*[volume_points(v, faces, args.n_vol, rng)
                       for v in tqdm(verts, desc="Occupancy")])
    vols, occs = np.stack(vols), np.stack(occs)

    # per-frame centre, one shared scale (shape is shared, so scale must be too)
    centers_w = surf_w.mean(1)                                                         # (T,3)
    S = float(2 * np.abs(surf_w - centers_w[:, None]).max())
    surf_n = (surf_w - centers_w[:, None]) / S
    vol_n = (vols - centers_w[:, None]) / S
    verts_n = (verts - centers_w[:, None]) / S

    to_t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
    surf_t = to_t(surf_n)
    bmin, bmax = surf_t.min(1).values, surf_t.max(1).values
    pad = (bmax - bmin) * 0.025
    data = {
        "points": torch.cat([to_t(vol_n), surf_t], 1),
        "occ": to_t(occs, torch.bool),
        "bbox_min": (bmin - pad)[:, None, None, :],
        "bbox_max": (bmax + pad)[:, None, None, :],
    }
    centers_t = to_t(centers_w / S)

    # ---------------- frame-0 prediction ----------------
    warm = None
    if args.warm_start:  # ADDED: primitives from a frame-by-frame run, world units
        import glob, re
        files = {int(re.search(r"frame_(\d+)\.npz$", f).group(1)): f for f in glob.glob(os.path.join(args.warm_start, "frame_*.npz"))}
        missing = [f for f in frame_ids if f not in files]
        if missing:
            raise FileNotFoundError(f"--warm-start run lacks frames {missing[:5]}...")
        warm = [PredictionHandler.from_npz(files[f]) for f in frame_ids]
        w0 = warm[0]
        ben0 = np.asarray(w0.bending[0])
        pred = {"scale": np.mean([np.asarray(h.scale[0]) for h in warm], 0),
                "exponents": np.mean([np.asarray(h.exponents[0]) for h in warm], 0),
                "tapering": np.mean([np.asarray(h.tapering[0]) for h in warm], 0),
                "translation": np.asarray(w0.translation[0]), "rotation": np.asarray(w0.rotation[0]),
                "kb": ben0[..., 0::2], "alpha": ben0[..., 1::2],
                "exist": np.asarray(w0.exist[0]).reshape(-1) > 0.5}
        print(f"Warm start from {args.warm_start} ({len(warm)} frames)")
    else:
        pred = predict_frame0(surf_w[0], args.ckpt_dir, args.ckpt_file, dev)
    exist_np = pred["exist"]
    init = {k: pred[k] for k in ("rotation", "exponents", "tapering", "alpha")}
    init["scale"] = pred["scale"] / S
    init["translation"] = (pred["translation"] - centers_w[0]) / S
    init["kb"] = pred["kb"] * S
    print(f"Network predicted {exist_np.sum()} primitives")

    model = TemporalSuperQ(init, exist_np, T).to(dev)
    exist = to_t(exist_np, torch.bool)

    # ---------------- stage 1: frame 0 only ----------------
    opt = torch.optim.Adam(model.param_groups())
    best = run_stage(model, data, exist, 1, 0 if warm else args.stage1_iters, opt, "Stage 1 (frame 0)",
                     frame_pool=[0])  # ADDED: skipped when warm-starting (frame 0 is already fitted)
    model.load_state_dict(best)

    with torch.no_grad():
        # drop primitives that cover (almost) no surface at frame 0 -- once, so it is consistent in time
        sd0 = model.per_primitive_sdf(surf_t[:1], [0])[0]
        sd0 = torch.where(exist[:, None], sd0, torch.full_like(sd0, float("inf")))
        counts = torch.bincount(sd0.argmin(0), minlength=len(exist))
        exist = exist & (counts > 5)
        sd0 = torch.where(exist[:, None], sd0, torch.full_like(sd0, float("inf")))
        labels0 = sd0.argmin(0)                                                          # (S,)
        print(f"Kept {int(exist.sum())} primitives after frame-0 fit")

        # label mesh vertices with their frame-0 primitive (exported for downstream use)
        vn = to_t(verts_n)
        sdv = model.per_primitive_sdf(vn[:1], [0])[0]
        sdv = torch.where(exist[:, None], sdv, torch.full_like(sdv, float("inf")))
        vlabels = sdv.argmin(0)
        # Kabsch per primitive per frame on the corresponding surface samples
        # (dense and area-uniform, unlike mesh vertices)
        R0, t0 = model.rotation([0])[0], model.translation[0]
        sp = surf_t.double()
        Rg, tg = kabsch(sp[:1].expand(T, -1, -1), sp)                                    # whole-body fallback
        Rs, ts = [], []
        for k in range(len(exist)):
            sel = labels0 == k
            if exist[k] and sel.sum() >= 10:
                Rk, tk = kabsch(sp[:1, sel].expand(T, -1, -1), sp[:, sel])
            else:
                Rk, tk = Rg, tg
            Rs.append((Rk @ R0[k].double()).float())
            ts.append(((Rk @ t0[k].double()[:, None]).squeeze(-1) + tk).float())
        Rinit, tinit = torch.stack(Rs, 1), torch.stack(ts, 1)                           # (T,N,3,3)
        model.raw_rotation.data = mat2quat(Rinit.cpu()).to(dev)
        model.translation.data = tinit
        model.raw_bending.data = model.raw_bending.data[:1].repeat(T, 1, 1)
        anchor = (Rinit.detach().clone(), tinit.detach().clone())  # ADDED: Kabsch poses = anchor targets
        if warm is not None:  # ADDED: per-frame pose and bending from the frame-by-frame run
            Rw = torch.stack([to_t(np.asarray(h.rotation[0])) for h in warm])
            tw = torch.stack([to_t((np.asarray(h.translation[0]) - centers_w[k]) / S) for k, h in enumerate(warm)])
            model.raw_rotation.data = mat2quat(Rw.cpu()).to(dev)
            model.translation.data = tw
            raw_b = []
            for k, h in enumerate(warm):
                b = np.asarray(h.bending[0]); kb = to_t(b[..., 0::2] * S); al = to_t(b[..., 1::2])
                rk = torch.logit((kb * min_radius(model.scale()[0], model.tapering()[0])).clamp(1e-6, 1 - 1e-6))
                ra = torch.stack([torch.sin(al), torch.cos(al)], -1).flatten(-2)
                raw_b.append(torch.cat([rk, ra], -1))
            model.raw_bending.data = torch.stack(raw_b)

    # ---------------- stage 2: joint over all frames ----------------
    opt = torch.optim.Adam(model.param_groups(args.shape_lr_mult))
    best = run_stage(model, data, exist, args.frames_per_step, args.stage2_iters, opt, "Stage 2 (all frames)",
                     labels0=labels0, centers=centers_t, w_assign=args.w_assign,
                     w_vel=args.w_vel, w_acc=args.w_acc, seed=args.seed + 1,
                     anchor=anchor, w_anchor=args.w_anchor)  # ADDED
    model.load_state_dict(best)

    # ---------------- evaluation ----------------
    metrics = {"sequence": name, "frames": frame_ids, "n_primitives": int(exist.sum()), "per_frame": []}
    Miou = data["occ"].shape[1]
    with torch.no_grad():
        for t in range(T):
            sd = model.per_primitive_sdf(data["points"][t:t + 1], [t])[0]
            sd = torch.where(exist[:, None], sd, torch.full_like(sd, float("inf")))
            occ_pred = sd[:, :Miou].min(0).values < 0
            gt = data["occ"][t]
            iou = (occ_pred & gt).sum().item() / max((occ_pred | gt).sum().item(), 1)
            surf_sd = sd[:, Miou:].min(0).values
            consist = (sd[:, Miou:].argmin(0) == labels0).float().mean().item()
            metrics["per_frame"].append({"frame": frame_ids[t], "iou": iou,
                                         "mean_abs_surface_sdf_world": surf_sd.abs().mean().item() * S,
                                         "assignment_consistency": consist})
    pf = metrics["per_frame"]
    metrics["mean_iou"] = float(np.mean([m["iou"] for m in pf]))
    metrics["min_iou"] = float(np.min([m["iou"] for m in pf]))
    metrics["mean_assignment_consistency"] = float(np.mean([m["assignment_consistency"] for m in pf]))
    metrics["runtime_s"] = time.time() - t_start
    metrics["args"] = vars(args)

    # ---------------- export (world space) ----------------
    exist_np = exist.cpu().numpy()
    N = len(exist_np)
    with torch.no_grad():
        s_w = (model.scale()[0] * S).cpu().numpy()
        e = model.exponents()[0].cpu().numpy()
        tap = model.tapering()[0].cpu().numpy()
        R = model.rotation().cpu().numpy()
        tr = (model.translation * S + to_t(centers_w)[:, None]).cpu().numpy()
        kb, alpha = model.bending()
        kb = (kb / S).cpu().numpy()
        alpha = alpha.cpu().numpy()
        labels_np = labels0.cpu().numpy()
    bending = np.stack([kb, alpha], -1).reshape(T, N, 6)

    np.savez_compressed(os.path.join(out_dir, "sequence.npz"), frames=np.array(frame_ids), exist=exist_np,
                        scale=s_w, exponents=e, tapering=tap, rotation=R, translation=tr, bending=bending,
                        vertex_labels=vlabels.cpu().numpy(), surface_face_idx=face_idx, surface_bary=bary,
                        surface_labels=labels_np)
    onehot = np.eye(N, dtype=np.float32)[labels_np]
    for t, fid in enumerate(tqdm(frame_ids, desc="Export")):
        h = PredictionHandler({
            "names": [f"{name}_{fid:04d}"], "pc": surf_w[t][None], "assign_matrix": onehot[None],
            "scale": s_w[None], "rotation": R[t][None], "translation": tr[t][None], "exponents": e[None],
            "exist": exist_np[None].astype(np.float32), "tapering": tap[None], "bending": bending[t][None],
        })
        h.save_npz(os.path.join(out_dir, f"frame_{fid:04d}.npz"))
        h.get_mesh(0, resolution=args.mesh_res).export(os.path.join(out_dir, f"frame_{fid:04d}.obj"))
        trimesh.Trimesh(verts[t], faces, process=False).export(os.path.join(out_dir, f"gt_{fid:04d}.obj"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nmean IoU {metrics['mean_iou']:.3f} (min {metrics['min_iou']:.3f}), "
          f"assignment consistency {metrics['mean_assignment_consistency']:.3f}, "
          f"{metrics['runtime_s'] / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
