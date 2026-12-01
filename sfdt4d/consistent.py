"""Consistent superquadrics across deformed versions of one shape.

Pipeline for a reference shape X and a deformed shape Y with known point
correspondence (same SurfaceSamples evaluated on both):

  1. predict(X) with the network, fit it with ConsistentSQOptimization
  2. surface_labels(): which primitive owns each surface point of X
  3. transfer_by_procrustes(): move each primitive rigidly with its own points X -> Y
  4. ConsistentSQOptimization on Y, started from the transferred primitives,
     with X's exist mask, X's normalisation, a label loss, size/roundness/taper
     fixed, and a pose anchor.

The network is never run on Y, so Y has exactly X's primitives by construction.
"""
import os
from types import SimpleNamespace

import numpy as np
import torch

from superflex.optimization import SuperQOptimization
from superflex.utils.predictions_handler import PredictionHandler

HANDLER_KEYS = ["assign_matrix", "scale", "rotation", "translation", "exponents",
                "exist", "tapering", "bending"]


# ------------------------------------------------------------- prediction ---

def load_model(checkpoint_folder: str, device: str, checkpoint_file: str = "ckpt.pt"):
    # Imported here: importing the model compiles the PVCNN CUDA kernels.
    from omegaconf import OmegaConf
    from superflex.superflex import SuperFlex

    cfg = OmegaConf.load(os.path.join(checkpoint_folder, "config.yaml"))
    ckpt = torch.load(os.path.join(checkpoint_folder, checkpoint_file), map_location=device,
                      weights_only=False)
    model = SuperFlex(cfg.superflex).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.eval()


@torch.no_grad()
def predict(model, points: np.ndarray, device: str, name: str = "X") -> PredictionHandler:
    """Same as run_predictions() in demo_optimization.py, for 4096 y-up points.
    Returns primitives in the input's (world) units."""
    from superflex.data.dataloader import normalize_points, denormalize_outdict

    assert points.shape == (4096, 3), "SuperFlex expects 4096 input points"
    pts_n, t, s = normalize_points(points.astype(np.float32))
    out = model(torch.from_numpy(pts_n).float()[None].to(device))
    out = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in out.items()}
    out = denormalize_outdict(out, np.array([t]), np.array([s]))
    return PredictionHandler.from_outdict(out, torch.from_numpy(points)[None], [name])


def single_handler(src: PredictionHandler, idx: int, pc: np.ndarray, name: str) -> PredictionHandler:
    """Copy one item of a handler into a fresh 1-item handler (with new points)."""
    d = {k: np.array(getattr(src, k)[idx:idx + 1], copy=True) for k in HANDLER_KEYS}
    d["names"] = np.array([name])
    d["pc"] = pc[None].astype(np.float32)
    h = PredictionHandler(d)
    h.colors = src.colors  # keep slot colours identical across frames
    return h


# ----------------------------------------------------------- optimisation ---

class ConsistentSQOptimization(SuperQOptimization):
    """SuperFlex's optimiser for one frame, changed so every frame keeps the same primitives.

      * normalisation fixed to frame X's, so a size means the same thing on every frame
      * label loss: each tracked surface point should lie on the primitive that owned it on X
      * fix_shape: size, roundness and taper are held fixed (to `shape` if given, else to the
        values the primitives arrive with); only pose and bending are fitted
      * pose anchor: each primitive's position and rotation stay near where its own points
        moved it (the Procrustes-transferred pose this frame starts from)
      * update_handler() also converts bending back to world units (SuperFlex forgets to)
    Pruning and reorient are always off: both make per-frame decisions that would break
    the slot correspondence.

    The options of the rejected experiments are in sfdt4d/rejected.py (ExperimentSQOptimization).
    """

    def __init__(self, handler: PredictionHandler, surf_pts: np.ndarray, vol_pts: np.ndarray,
                 occ: np.ndarray, norm, labels: np.ndarray = None, w_label: float = 1.0,
                 fix_shape: bool = False, shape: dict = None, w_pose_anchor: float = 0.0,
                 device: str = "cuda"):
        assert surf_pts.shape == (4096, 3) and vol_pts.shape == (100_000, 3), \
            "SuperQOptimization hard-codes 100k volume + 4096 surface points"
        object.__setattr__(self, "_fixed_norm", norm)  # needed by normalize(), which the parent calls
        f = lambda a, dt=torch.float32: [torch.as_tensor(a, dtype=dt, device=device)]
        super().__init__(handler, indices=[0], device=device, cfg=self._superflex_cfg(),
                         external_data={"points": f(surf_pts), "points_iou": f(vol_pts),
                                        "occupancies": f(occ, torch.bool)})

        self.w_label = w_label
        self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.long, device=device)

        if shape is not None:  # exactly these raw values, not a round trip through world units
            with torch.no_grad():
                self.raw_scale.copy_(shape["raw_scale"].to(device))
                self.raw_exponents.copy_(shape["raw_exponents"].to(device))
        self.frozen = self._frozen_parameters(fix_shape)  # run_stage never trains these

        self.w_pose_anchor = w_pose_anchor
        with torch.no_grad():
            self.pose0 = (self.translation.detach().clone(), self.rotation().detach().clone())

    def _superflex_cfg(self):
        return SimpleNamespace(tapering=True, bending=True, reorient=False, pruning=False,
                               w_sdf=1.0, w_bbox=1.0, w_overlap=1.0)

    def _frozen_parameters(self, fix_shape: bool) -> set:
        return set(INTRINSIC) | {"raw_tapering"} if fix_shape else set()

    # parent version renormalises every shape by its own centroid/extent
    def normalize(self):
        t, s = self._fixed_norm
        B = self.points.shape[0]
        t = torch.as_tensor(t, dtype=torch.float32, device=self.device).view(1, 3).expand(B, 3)
        s = torch.full((B,), float(s), device=self.device)
        self.points = (self.points - t[:, None]) / s.view(-1, 1, 1)
        self.normalization_translation, self.normalization_scale = t, s
        with torch.no_grad():
            self.translation.data = (self.translation.data - t[:, None]) / s.view(-1, 1, 1)
            new_s = self.scale() / s.view(-1, 1, 1)
            self.raw_scale.data = torch.log(torch.clamp(new_s - self.minS, min=1e-6))
        return t, s

    def raw_intrinsics(self) -> dict:
        """Size and roundness, to hold fixed on later frames (the `shape` argument)."""
        return {"raw_scale": self.raw_scale.detach().clone(),
                "raw_exponents": self.raw_exponents.detach().clone()}

    def surface_sdfs(self):
        surf = self.points[:, self.M_points_iou:].transpose(1, 2).contiguous()
        return self.sdf_batch(surf)  # (B, N, 4096)

    def _per_slot_mean(self, d: torch.Tensor) -> torch.Tensor:
        """d (B, N) -> mean over existing slots, (B,)."""
        m = self.exist_mask.float()
        return (d * m).sum(1) / m.sum(1).clamp(min=1)

    def compute_losses(self, forward_out):
        loss, logs = super().compute_losses(forward_out)  # SuperFlex: IoU, surface SDF, bbox, overlap
        loss = self._add_pose_anchor(loss, logs)
        loss = self._add_label_loss(loss, logs)
        return loss, logs

    def _add_pose_anchor(self, loss, logs):
        """Squared distance of each primitive's position and rotation from its starting pose."""
        if self.w_pose_anchor > 0:
            t0, R0 = self.pose0
            d = ((self.translation - t0) ** 2).sum(-1) + ((self.rotation() - R0) ** 2).sum((-1, -2))
            l_pose = self._per_slot_mean(d)
            loss = loss + self.w_pose_anchor * l_pose
            logs["pose_anchor"] = l_pose
        return loss

    def _add_label_loss(self, loss, logs):
        """Mean distance of each tracked point from the surface of its own primitive."""
        if self.labels is not None and self.w_label > 0:
            sdf = self.surface_sdfs()
            own = sdf.gather(1, self.labels.view(1, 1, -1).expand(sdf.shape[0], 1, -1)).squeeze(1)
            # untruncated, so it still pulls when a primitive is far from its points
            l_label = own.abs().mean(dim=1)
            loss = loss + self.w_label * l_label
            logs["label"] = l_label
        return loss

    def update_handler(self, denormalize=True, compute_meshes=False):
        """Write fitted params back in world units (bending kb divided by the scale,
        which the parent forgets to do)."""
        h, idx = self.pred_handler, self.indices[0]
        mask = self.exist_mask[0].cpu().numpy()
        ns = float(self.normalization_scale[0]) if denormalize else 1.0
        nt = self.normalization_translation[0].detach().cpu().numpy() if denormalize else 0.0
        g = lambda x: x[0][mask].detach().cpu().numpy()
        h.scale[idx][mask] = g(self.scale()) * ns
        h.translation[idx][mask] = g(self.translation) * ns + nt
        h.exponents[idx][mask] = g(self.exponents())
        h.rotation[idx][mask] = g(self.rotation())
        # a disabled deformation (rejected experiments only) is ignored by the SDF, so export it as zero
        h.tapering[idx][mask] = g(self.tapering()) if self.enable_tapering else 0.0
        kb, alpha = self.bending()
        h.bending[idx][mask] = (g(torch.stack([kb / ns, alpha], dim=-1).flatten(start_dim=2))
                                if self.enable_bending else 0.0)
        if compute_meshes:
            return h, [h.get_mesh(idx, resolution=30)]
        return h


POSE = ("translation", "raw_rotation")
DEFORM = ("raw_tapering", "raw_bending")
INTRINSIC = ("raw_scale", "raw_exponents")
BASE_LR = {"raw_scale": 2e-2, "raw_exponents": 1e-2, "raw_tapering": 7e-3, "raw_bending": 6e-3}


def run_stage(opt: ConsistentSQOptimization, trainable, iters: int, lr_mult: dict = None,
              log_every: int = 0, tag: str = ""):
    """Adam on a subset of parameters; keeps and restores the best iterate.

    Every parameter keeps requires_grad=True and the subset is chosen only by what
    Adam is given. Toggling requires_grad between stages breaks under torch.compile:
    the graph traced in the pose-only stage is reused in the next stage, so the
    re-enabled parameters silently get grad=None and never move."""
    lr_mult = lr_mult or {}
    groups = []
    for name, p in opt.named_parameters():
        on = name in trainable and name not in opt.frozen
        p.requires_grad_(True)
        if on:
            groups.append({"params": [p], "lr": BASE_LR.get(name, 2e-3) * lr_mult.get(name, 1.0)})
    if not groups or iters <= 0:
        return None
    adam = torch.optim.Adam(groups)
    names = [n for n, _ in opt.named_parameters()]
    best, best_loss = None, float("inf")
    for it in range(iters):
        opt.zero_grad(set_to_none=True)  # all parameters, incl. ones Adam does not own
        loss, logs = opt.compute_losses(opt.forward())
        loss = loss.mean()
        if torch.isnan(loss):
            print(f"[{tag}] nan loss at iter {it}, stopping stage")
            break
        loss.backward()
        mask = getattr(opt, "bend_grad_mask", None)   # rejected bend_mode="single" only (rejected.py)
        if mask is not None and opt.raw_bending.grad is not None:
            opt.raw_bending.grad.mul_(mask)
        adam.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best = {n: p.detach().clone() for n, p in opt.named_parameters()}
        if log_every and it % log_every == 0:
            extra = " ".join(f"{k}={v.mean().item():.4f}" for k, v in logs.items())
            print(f"[{tag}] it {it:4d} loss {loss.item():.4f} {extra}")
    with torch.no_grad():
        params = dict(opt.named_parameters())
        for n in names:
            params[n].copy_(best[n])
    return best_loss


@torch.no_grad()
def evaluate(opt: ConsistentSQOptimization) -> dict:
    _, logs = opt.compute_losses(opt.forward())
    return {k: float(v.mean()) for k, v in logs.items()}


# --------------------------------------------------------------- transfer ---

@torch.no_grad()
def surface_labels(opt: ConsistentSQOptimization) -> np.ndarray:
    """Owner of each surface point = existing primitive with the lowest SDF."""
    sdf = opt.surface_sdfs()[0]                         # (N, 4096)
    sdf[~opt.exist_mask[0]] = float("inf")
    return torch.argmin(sdf, dim=0).cpu().numpy()


def kabsch(P: np.ndarray, Q: np.ndarray):
    """R, t minimising ||R P + t - Q|| (rows are points)."""
    mp, mq = P.mean(0), Q.mean(0)
    H = (P - mp).T @ (Q - mq)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, mq - R @ mp, S


def transfer_by_procrustes(h: PredictionHandler, labels: np.ndarray, src: np.ndarray,
                           dst: np.ndarray, min_pts: int = 30) -> dict:
    """Move every existing primitive of 1-item handler `h` (in place, world units)
    by the rigid motion of its own surface points src -> dst.

    Primitives owning too few points, or points that are nearly collinear,
    borrow the nearest surface points to their centre instead.
    Tapering/bending live in the primitive's local frame, so they ride along."""
    stats = {}
    for k in np.flatnonzero(np.asarray(h.exist[0]).reshape(-1) > 0.5):
        sel = np.flatnonzero(labels == k)
        R = None
        if len(sel) >= min_pts:
            R, t, S = kabsch(src[sel], dst[sel])
            if S[1] < 1e-3 * S[0]:  # degenerate (line-like) support
                R = None
        if R is None:
            near = np.argsort(np.linalg.norm(src - h.translation[0, k], axis=1))
            sel = near[:max(min_pts, 4 * len(sel))]
            R, t, _ = kabsch(src[sel], dst[sel])
        h.rotation[0, k] = R @ h.rotation[0, k]
        h.translation[0, k] = R @ h.translation[0, k] + t
        stats[int(k)] = len(sel)
    return stats
