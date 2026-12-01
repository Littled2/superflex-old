"""The optimiser with every option we tested, including the rejected ones (Nov 2026 bear sweep).

The final method (fit_sequence.py) uses ConsistentSQOptimization from sfdt4d/consistent.py.
ExperimentSQOptimization adds the other options on top, so that run_dt4d.py can reproduce the
earlier results. Each option does nothing unless its weight is above zero or its mode is selected.

  size and roundness    intrinsics="hard" / "none"     fixed to X's / free (the final method's two cases)
                        intrinsics="soft", w_intr      L2 pull towards X's values            (rejected)
  taper                 taper_mode="freeze-x" / "on"   fixed to X's / free (the final method's two cases)
                        taper_mode="off"               switched off everywhere               (rejected)
  bending               bend_mode="full"               free (the final method)
                        bend_mode="single"             only along each primitive's longest axis  (rejected)
                        bend_mode="off" / "freeze-x"   switched off / fixed to X's           (rejected)
  bending penalties     w_deform_temporal              taper/bend stay near the previous frame's (rejected)
                        w_deform_x                     taper/bend stay near X's (ref_deform)  (rejected)
                        w_deform_l1                    L1 (lasso-style) on the change from the
                                                       previous frame                         (rejected)

Result of the sweep: the bending penalties and restricted bending cost fit without reducing
jitter, and the soft tie did no better than fixing size and shape.
"""
import numpy as np
import torch
from types import SimpleNamespace

from sfdt4d.consistent import ConsistentSQOptimization, PredictionHandler, INTRINSIC
from superflex.optimization import SuperQOptimization

TAPER_MODES = ("on", "off", "freeze-x")
BEND_MODES = ("full", "single", "off", "freeze-x")
# bending channels are ordered (z, x, y); channel c bends the primitive along that local axis
AXIS_TO_BEND_CHANNEL = {0: 1, 1: 2, 2: 0}


def bend_channel_for_longest_axis(scale: np.ndarray) -> np.ndarray:
    """(N, 3) world scales -> (N,) bending channel that bends each primitive along its longest axis."""
    return np.array([AXIS_TO_BEND_CHANNEL[int(a)] for a in np.argmax(scale, axis=-1)], dtype=np.int64)


class ExperimentSQOptimization(ConsistentSQOptimization):
    """ConsistentSQOptimization with every option of the experiments (see the module docstring)."""

    def __init__(self, handler: PredictionHandler, surf_pts: np.ndarray, vol_pts: np.ndarray,
                 occ: np.ndarray, norm, labels: np.ndarray = None, ref_intrinsics: dict = None,
                 intrinsics: str = "none", w_label: float = 1.0, w_intr: float = 10.0,
                 taper_mode: str = "on", bend_mode: str = "full", bend_axis: np.ndarray = None,
                 ref_deform: dict = None, w_pose_anchor: float = 0.0, w_deform_temporal: float = 0.0,
                 w_deform_x: float = 0.0, w_deform_l1: float = 0.0, device: str = "cuda"):
        assert intrinsics in ("hard", "soft", "none")
        assert taper_mode in TAPER_MODES and bend_mode in BEND_MODES
        if intrinsics != "none":
            assert ref_intrinsics is not None, "hard/soft sharing needs X's raw intrinsics"
        if bend_mode == "single":
            assert bend_axis is not None, "bend_mode='single' needs bend_axis (one channel per slot)"
        if w_deform_x > 0:
            assert ref_deform is not None, "w_deform_x needs X's deformation (ref_deform)"
        # read by _superflex_cfg() and _frozen_parameters() while the parent constructor runs
        object.__setattr__(self, "taper_mode", taper_mode)
        object.__setattr__(self, "bend_mode", bend_mode)
        object.__setattr__(self, "intrinsics", intrinsics)
        super().__init__(handler, surf_pts, vol_pts, occ, norm, labels=labels, w_label=w_label,
                         fix_shape=False, shape=ref_intrinsics if intrinsics == "hard" else None,
                         w_pose_anchor=w_pose_anchor, device=device)

        # soft size/shape tie
        self.w_intr = w_intr
        self.ref = None if ref_intrinsics is None else {k: v.detach().to(device).clone()
                                                         for k, v in ref_intrinsics.items()}

        # bend_mode="single": gradient mask applied to raw_bending in run_stage after every backward()
        # (a tensor hook can receive None under torch.compile). Adam with an always-zero gradient
        # makes no update, so masked entries stay put.
        self.bend_grad_mask = None
        if bend_mode == "single":
            # raw_bending = [k_z, k_x, k_y, sin a_z, cos a_z, sin a_x, cos a_x, sin a_y, cos a_y]
            ch = torch.as_tensor(bend_axis, dtype=torch.long, device=device).view(1, -1)  # (1, N)
            m = torch.zeros_like(self.raw_bending)
            m.scatter_(-1, ch.unsqueeze(-1), 1.0)
            m.scatter_(-1, (3 + 2 * ch).unsqueeze(-1), 1.0)
            m.scatter_(-1, (4 + 2 * ch).unsqueeze(-1), 1.0)
            self.bend_grad_mask = m

        # bending penalties: references are this frame's start (= previous frame's fit) and X's
        self.w_deform_temporal, self.w_deform_x, self.w_deform_l1 = w_deform_temporal, w_deform_x, w_deform_l1
        with torch.no_grad():
            self.deform0 = {k: v.detach().clone() for k, v in self.deform_features().items()}
        self.deform_ref = None if ref_deform is None else {k: v.detach().to(device).clone()
                                                            for k, v in ref_deform.items()}

    def _superflex_cfg(self):
        return SimpleNamespace(tapering=self.taper_mode != "off", bending=self.bend_mode != "off",
                               reorient=False, pruning=False, w_sdf=1.0, w_bbox=1.0, w_overlap=1.0)

    def _frozen_parameters(self, fix_shape: bool) -> set:
        frozen = set(INTRINSIC) if self.intrinsics == "hard" else set()
        if self.taper_mode in ("off", "freeze-x"):
            frozen.add("raw_tapering")
        if self.bend_mode in ("off", "freeze-x"):
            frozen.add("raw_bending")
        return frozen

    def compute_losses(self, forward_out):
        # same order as before the split, so earlier results reproduce exactly
        loss, logs = SuperQOptimization.compute_losses(self, forward_out)
        loss = self._add_pose_anchor(loss, logs)
        loss = self._add_bending_penalties(loss, logs)
        loss = self._add_label_loss(loss, logs)
        loss = self._add_soft_intrinsics(loss, logs)
        return loss, logs

    def deform_features(self) -> dict:
        """Tapering and bending in a form that is safe to compare between shapes:
        taper (B,N,2) in (-1,1); bend (B,N,3,2) = curvature fraction * (cos a, sin a),
        so the bending angle stops mattering as the curvature goes to zero."""
        k = torch.sigmoid(self.raw_bending[..., :3])
        a = self.raw_bending[..., 3:].view(*self.raw_bending.shape[:-1], 3, 2)
        a = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # (sin, cos)
        return {"taper": self.tapering(), "bend": k.unsqueeze(-1) * a}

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

    def _add_bending_penalties(self, loss, logs):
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
        return loss

    def _add_soft_intrinsics(self, loss, logs):
        if self.intrinsics == "soft":
            m = self.exist_mask.unsqueeze(-1).float()
            d = ((self.raw_scale - self.ref["raw_scale"]) ** 2 * m).sum((1, 2)) + \
                ((self.raw_exponents - self.ref["raw_exponents"]) ** 2 * m).sum((1, 2))
            l_intr = d / m.sum((1, 2)).clamp(min=1)
            loss = loss + self.w_intr * l_intr
            logs["intr"] = l_intr
        return loss
