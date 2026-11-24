"""Consistent superquadrics across deformed versions of one shape.

Pipeline for a reference shape X and a deformed shape Y with known point
correspondence (same SurfaceSamples evaluated on both):

  1. predict(X) with the network, fit it with ConsistentSQOptimization
  2. surface_labels(): which primitive owns each surface point of X
  3. transfer_by_procrustes(): move each primitive rigidly with its own points X -> Y
  4. ConsistentSQOptimization on Y, started from the transferred primitives,
     with X's exist mask, X's normalisation, a label loss, and scale/exponents
     shared with X (hard) or tied to X (soft).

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

TAPER_MODES = ("on", "off", "freeze-x")
BEND_MODES = ("full", "single", "off", "freeze-x")
# bending channels are ordered (z, x, y); channel c bends the primitive along that local axis
AXIS_TO_BEND_CHANNEL = {0: 1, 1: 2, 2: 0}


def bend_channel_for_longest_axis(scale: np.ndarray) -> np.ndarray:
    """(N, 3) world scales -> (N,) bending channel that bends each primitive along its longest axis."""
    return np.array([AXIS_TO_BEND_CHANNEL[int(a)] for a in np.argmax(scale, axis=-1)], dtype=np.int64)


class ConsistentSQOptimization(SuperQOptimization):
    """SuperQOptimization for one shape, with:
      * a fixed normalisation frame (X's), so scales mean the same thing on every frame
      * an optional label loss: surface point i should lie on primitive labels[i]
      * shared intrinsics: 'hard' (copy X's scale/exponents and freeze them),
        'soft' (L2 pull towards X's raw values) or 'none'
      * hard constraints on tapering/bending (taper_mode, bend_mode):
          off      - deformation disabled in the SDF and exported as zero
          freeze-x - kept at the value carried over from the previous frame (i.e. X's)
          single   - (bending only) just the channel along bend_axis[k] is optimised
      * soft regularisers, all measured from values fixed at construction:
          w_pose_anchor      - pose stays near its initial (Procrustes-transferred) value
          w_deform_temporal  - taper/bend stay near their initial (= previous frame's) value
          w_deform_x         - taper/bend stay near X's values (ref_deform)
          w_deform_l1        - L1 (lasso-style) on the change in taper/bend from the previous
                               frame: most primitives keep their deformation, a few may change a lot
      * a fix for update_handler(), which does not denormalise bending curvature
    Pruning and reorient are always off: both make per-shape decisions that
    would break the slot correspondence.
    """

    def __init__(self, handler: PredictionHandler, surf_pts: np.ndarray, vol_pts: np.ndarray,
                 occ: np.ndarray, norm, labels: np.ndarray = None, ref_intrinsics: dict = None,
                 intrinsics: str = "none", w_label: float = 1.0, w_intr: float = 10.0,
                 taper_mode: str = "on", bend_mode: str = "full", bend_axis: np.ndarray = None,
                 ref_deform: dict = None, w_pose_anchor: float = 0.0, w_deform_temporal: float = 0.0,
                 w_deform_x: float = 0.0, w_deform_l1: float = 0.0, device: str = "cuda"):
        assert surf_pts.shape == (4096, 3) and vol_pts.shape == (100_000, 3), \
            "SuperQOptimization hard-codes 100k volume + 4096 surface points"
        assert intrinsics in ("hard", "soft", "none")
        assert taper_mode in TAPER_MODES and bend_mode in BEND_MODES
        if intrinsics != "none":
            assert ref_intrinsics is not None, "hard/soft sharing needs X's raw intrinsics"
        if bend_mode == "single":
            assert bend_axis is not None, "bend_mode='single' needs bend_axis (one channel per slot)"
        if w_deform_x > 0:
            assert ref_deform is not None, "w_deform_x needs X's deformation (ref_deform)"
        # Must exist before the parent constructor calls self.normalize().
        object.__setattr__(self, "_fixed_norm", norm)

        cfg = SimpleNamespace(tapering=taper_mode != "off", bending=bend_mode != "off",
                              reorient=False, pruning=False, w_sdf=1.0, w_bbox=1.0, w_overlap=1.0)
        f = lambda a, dt=torch.float32: [torch.as_tensor(a, dtype=dt, device=device)]
        super().__init__(handler, indices=[0], device=device, cfg=cfg,
                         external_data={"points": f(surf_pts), "points_iou": f(vol_pts),
                                        "occupancies": f(occ, torch.bool)})

        self.intrinsics, self.w_label, self.w_intr = intrinsics, w_label, w_intr
        self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.long, device=device)
        self.ref = None
        if ref_intrinsics is not None:
            self.ref = {k: v.detach().to(device).clone() for k, v in ref_intrinsics.items()}
            if intrinsics == "hard":  # exactly X's values, not a float round trip
                with torch.no_grad():
                    self.raw_scale.copy_(self.ref["raw_scale"])
                    self.raw_exponents.copy_(self.ref["raw_exponents"])

        # --- hard constraints: parameters run_stage must never train ---------
        self.taper_mode, self.bend_mode = taper_mode, bend_mode
        self.frozen = set()
        if intrinsics == "hard":
            self.frozen |= set(INTRINSIC)
        if taper_mode in ("off", "freeze-x"):
            self.frozen.add("raw_tapering")
        if bend_mode in ("off", "freeze-x"):
            self.frozen.add("raw_bending")
        self.bend_grad_mask = None
        if bend_mode == "single":
            # raw_bending = [k_z, k_x, k_y, sin a_z, cos a_z, sin a_x, cos a_x, sin a_y, cos a_y]
            ch = torch.as_tensor(bend_axis, dtype=torch.long, device=device).view(1, -1)  # (1, N)
            m = torch.zeros_like(self.raw_bending)
            m.scatter_(-1, ch.unsqueeze(-1), 1.0)
            m.scatter_(-1, (3 + 2 * ch).unsqueeze(-1), 1.0)
            m.scatter_(-1, (4 + 2 * ch).unsqueeze(-1), 1.0)
            # Applied to raw_bending.grad after every backward() in run_stage (a tensor hook
            # can receive None under torch.compile). Adam with an always-zero gradient makes
            # no update, so masked entries stay put.
            self.bend_grad_mask = m

        # --- anchors for the soft regularisers (values at construction) ------
        self.w_pose_anchor, self.w_deform_temporal, self.w_deform_x = w_pose_anchor, w_deform_temporal, w_deform_x
        self.w_deform_l1 = w_deform_l1
        with torch.no_grad():
            self.pose0 = (self.translation.detach().clone(), self.rotation().detach().clone())
            self.deform0 = {k: v.detach().clone() for k, v in self.deform_features().items()}
        self.deform_ref = None if ref_deform is None else {k: v.detach().to(device).clone()
                                                            for k, v in ref_deform.items()}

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
        return {"raw_scale": self.raw_scale.detach().clone(),
                "raw_exponents": self.raw_exponents.detach().clone()}

    def surface_sdfs(self):
        surf = self.points[:, self.M_points_iou:].transpose(1, 2).contiguous()
        return self.sdf_batch(surf)  # (B, N, 4096)

    def deform_features(self) -> dict:
        """Tapering and bending in a form that is safe to compare between shapes:
        taper (B,N,2) in (-1,1); bend (B,N,3,2) = curvature fraction * (cos a, sin a),
        so the bending angle stops mattering as the curvature goes to zero."""
        k = torch.sigmoid(self.raw_bending[..., :3])
        a = self.raw_bending[..., 3:].view(*self.raw_bending.shape[:-1], 3, 2)
        a = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # (sin, cos)
        return {"taper": self.tapering(), "bend": k.unsqueeze(-1) * a}

    def _per_slot_mean(self, d: torch.Tensor) -> torch.Tensor:
        """d (B, N) -> mean over existing slots, (B,)."""
        m = self.exist_mask.float()
        return (d * m).sum(1) / m.sum(1).clamp(min=1)

    def _deform_distance(self, ref: dict, p: int = 2) -> torch.Tensor:
        """Mean over existing slots of sum |cur - ref|^p (p=2: ridge-style, p=1: lasso-style)."""
        cur = self.deform_features()
        f = (lambda x: x ** 2) if p == 2 else torch.abs
        d = torch.zeros_like(self.exist_mask, dtype=torch.float32)
        if self.enable_tapering:
            d = d + f(cur["taper"] - ref["taper"]).sum(-1)
        if self.enable_bending:
            d = d + f(cur["bend"] - ref["bend"]).sum((-1, -2))
        return self._per_slot_mean(d)

    def compute_losses(self, forward_out):
        loss, logs = super().compute_losses(forward_out)
        if self.w_pose_anchor > 0:
            t0, R0 = self.pose0
            d = ((self.translation - t0) ** 2).sum(-1) + ((self.rotation() - R0) ** 2).sum((-1, -2))
            l_pose = self._per_slot_mean(d)
            loss = loss + self.w_pose_anchor * l_pose
            logs["pose_anchor"] = l_pose
        if self.w_deform_temporal > 0:
            l_dt = self._deform_distance(self.deform0)
            loss = loss + self.w_deform_temporal * l_dt
            logs["deform_temporal"] = l_dt
        if self.w_deform_x > 0:
            l_dx = self._deform_distance(self.deform_ref)
            loss = loss + self.w_deform_x * l_dx
            logs["deform_x"] = l_dx
        if self.w_deform_l1 > 0:
            l_l1 = self._deform_distance(self.deform0, p=1)
            loss = loss + self.w_deform_l1 * l_l1
            logs["deform_l1"] = l_l1
        if self.labels is not None and self.w_label > 0:
            sdf = self.surface_sdfs()
            own = sdf.gather(1, self.labels.view(1, 1, -1).expand(sdf.shape[0], 1, -1)).squeeze(1)
            # untruncated, so it still pulls when a primitive is far from its points
            l_label = own.abs().mean(dim=1)
            loss = loss + self.w_label * l_label
            logs["label"] = l_label
        if self.intrinsics == "soft":
            m = self.exist_mask.unsqueeze(-1).float()
            d = ((self.raw_scale - self.ref["raw_scale"]) ** 2 * m).sum((1, 2)) + \
                ((self.raw_exponents - self.ref["raw_exponents"]) ** 2 * m).sum((1, 2))
            l_intr = d / m.sum((1, 2)).clamp(min=1)
            loss = loss + self.w_intr * l_intr
            logs["intr"] = l_intr
        return loss, logs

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
        # a disabled deformation is ignored by the SDF, so export it as exactly zero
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
        mask = getattr(opt, "bend_grad_mask", None)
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
