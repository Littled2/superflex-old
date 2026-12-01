"""Consistent superquadrics across the frames of one animation.

For a reference frame X and a later frame Y with known point correspondence (the same
tracked surface points evaluated on both):

  1. predict(X) with the network, then fit it with ConsistentSQOptimization
  2. surface_labels(): which primitive owns each tracked point of X
  3. transfer_by_procrustes(): move each primitive rigidly with its own points, X -> Y
  4. ConsistentSQOptimization on Y, starting from the moved primitives, with X's primitives,
     X's normalisation, a label loss, size/roundness/taper held fixed, and a pose anchor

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

# names of the optimiser's parameters, in groups
POSE = ("translation", "raw_rotation")
DEFORMATION = ("raw_tapering", "raw_bending")
SHAPE = ("raw_scale", "raw_exponents")  # size and roundness
BASE_LEARNING_RATE = {"raw_scale": 2e-2, "raw_exponents": 1e-2, "raw_tapering": 7e-3, "raw_bending": 6e-3}


# ------------------------------------------------------------- prediction ---

def load_model(checkpoint_folder: str, device: str, checkpoint_file: str = "ckpt.pt"):
    # Imported here: importing the model compiles the PVCNN CUDA kernels.
    from omegaconf import OmegaConf
    from superflex.superflex import SuperFlex

    config = OmegaConf.load(os.path.join(checkpoint_folder, "config.yaml"))
    checkpoint = torch.load(os.path.join(checkpoint_folder, checkpoint_file), map_location=device,
                            weights_only=False)
    model = SuperFlex(config.superflex).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


@torch.no_grad()
def predict(model, points: np.ndarray, device: str, name: str = "X") -> PredictionHandler:
    """Same as run_predictions() in demo_optimization.py, for 4096 y-up points.
    Returns primitives in the input's (world) units."""
    from superflex.data.dataloader import normalize_points, denormalize_outdict

    assert points.shape == (4096, 3), "SuperFlex expects 4096 input points"
    normalised_points, centre, scale = normalize_points(points.astype(np.float32))
    output = model(torch.from_numpy(normalised_points).float()[None].to(device))
    output = {key: (value.cpu() if torch.is_tensor(value) else value) for key, value in output.items()}
    output = denormalize_outdict(output, np.array([centre]), np.array([scale]))
    return PredictionHandler.from_outdict(output, torch.from_numpy(points)[None], [name])


def single_handler(source: PredictionHandler, index: int, points: np.ndarray, name: str) -> PredictionHandler:
    """Copy one item of a handler into a fresh 1-item handler (with new points)."""
    data = {key: np.array(getattr(source, key)[index:index + 1], copy=True) for key in HANDLER_KEYS}
    data["names"] = np.array([name])
    data["pc"] = points[None].astype(np.float32)
    handler = PredictionHandler(data)
    handler.colors = source.colors  # keep primitive colours identical across frames
    return handler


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
    the correspondence between frames.
    """

    def __init__(self, handler: PredictionHandler, surface_points: np.ndarray, volume_points: np.ndarray,
                 occupancy: np.ndarray, normalisation, labels: np.ndarray = None, label_weight: float = 1.0,
                 fix_shape: bool = False, shape: dict = None, pose_anchor_weight: float = 0.0,
                 device: str = "cuda"):
        assert surface_points.shape == (4096, 3) and volume_points.shape == (100_000, 3), \
            "SuperQOptimization hard-codes 100k volume + 4096 surface points"
        object.__setattr__(self, "fixed_normalisation", normalisation)  # needed by normalize(), called by the parent
        as_tensor = lambda array, dtype=torch.float32: [torch.as_tensor(array, dtype=dtype, device=device)]
        config = SimpleNamespace(tapering=True, bending=True, reorient=False, pruning=False,
                                 w_sdf=1.0, w_bbox=1.0, w_overlap=1.0)
        super().__init__(handler, indices=[0], device=device, cfg=config,
                         external_data={"points": as_tensor(surface_points),
                                        "points_iou": as_tensor(volume_points),
                                        "occupancies": as_tensor(occupancy, torch.bool)})

        self.label_weight = label_weight
        self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.long, device=device)

        if shape is not None:  # exactly these raw values, not a round trip through world units
            with torch.no_grad():
                self.raw_scale.copy_(shape["raw_scale"].to(device))
                self.raw_exponents.copy_(shape["raw_exponents"].to(device))
        # parameters run_stage never trains
        self.frozen = set(SHAPE) | {"raw_tapering"} if fix_shape else set()

        self.pose_anchor_weight = pose_anchor_weight
        with torch.no_grad():
            self.start_translation = self.translation.detach().clone()
            self.start_rotation = self.rotation().detach().clone()

    # the parent version renormalises every frame by its own centre and size
    def normalize(self):
        centre, scale = self.fixed_normalisation
        batch_size = self.points.shape[0]
        centre = torch.as_tensor(centre, dtype=torch.float32, device=self.device).view(1, 3).expand(batch_size, 3)
        scale = torch.full((batch_size,), float(scale), device=self.device)
        self.points = (self.points - centre[:, None]) / scale.view(-1, 1, 1)
        self.normalization_translation, self.normalization_scale = centre, scale
        with torch.no_grad():
            self.translation.data = (self.translation.data - centre[:, None]) / scale.view(-1, 1, 1)
            new_scale = self.scale() / scale.view(-1, 1, 1)
            self.raw_scale.data = torch.log(torch.clamp(new_scale - self.minS, min=1e-6))
        return centre, scale

    def current_shape(self) -> dict:
        """Size and roundness, to hold fixed on later frames (the `shape` argument)."""
        return {"raw_scale": self.raw_scale.detach().clone(),
                "raw_exponents": self.raw_exponents.detach().clone()}

    def surface_distances(self):
        """Signed distance from every tracked surface point to every primitive, (batch, primitives, 4096)."""
        surface = self.points[:, self.M_points_iou:].transpose(1, 2).contiguous()
        return self.sdf_batch(surface)

    def mean_over_primitives(self, values: torch.Tensor) -> torch.Tensor:
        """(batch, primitives) -> mean over the primitives that exist, (batch,)."""
        exists = self.exist_mask.float()
        return (values * exists).sum(1) / exists.sum(1).clamp(min=1)

    def compute_losses(self, forward_output):
        loss, logs = super().compute_losses(forward_output)  # SuperFlex: IoU, surface SDF, bbox, overlap

        if self.pose_anchor_weight > 0:
            # squared distance of each primitive's position and rotation from its starting pose
            distance = (((self.translation - self.start_translation) ** 2).sum(-1)
                        + ((self.rotation() - self.start_rotation) ** 2).sum((-1, -2)))
            pose_anchor_loss = self.mean_over_primitives(distance)
            loss = loss + self.pose_anchor_weight * pose_anchor_loss
            logs["pose_anchor"] = pose_anchor_loss

        if self.labels is not None and self.label_weight > 0:
            # distance of each tracked point from the surface of its own primitive (untruncated,
            # so it still pulls when a primitive is far from its points)
            distances = self.surface_distances()
            own_labels = self.labels.view(1, 1, -1).expand(distances.shape[0], 1, -1)
            own_distance = distances.gather(1, own_labels).squeeze(1)
            label_loss = own_distance.abs().mean(dim=1)
            loss = loss + self.label_weight * label_loss
            logs["label"] = label_loss
        return loss, logs

    def update_handler(self, denormalize=True, compute_meshes=False):
        """Write the fitted parameters back in world units (bending curvature divided by the
        scale, which the parent forgets to do)."""
        handler, index = self.pred_handler, self.indices[0]
        exists = self.exist_mask[0].cpu().numpy()
        scale = float(self.normalization_scale[0]) if denormalize else 1.0
        centre = self.normalization_translation[0].detach().cpu().numpy() if denormalize else 0.0
        existing = lambda tensor: tensor[0][exists].detach().cpu().numpy()
        handler.scale[index][exists] = existing(self.scale()) * scale
        handler.translation[index][exists] = existing(self.translation) * scale + centre
        handler.exponents[index][exists] = existing(self.exponents())
        handler.rotation[index][exists] = existing(self.rotation())
        handler.tapering[index][exists] = existing(self.tapering())
        curvature, angle = self.bending()
        handler.bending[index][exists] = existing(torch.stack([curvature / scale, angle], dim=-1).flatten(start_dim=2))
        if compute_meshes:
            return handler, [handler.get_mesh(index, resolution=30)]
        return handler


def run_stage(optimiser: ConsistentSQOptimization, trainable, steps: int, learning_rate_multiplier: dict = None,
              log_every: int = 0, tag: str = ""):
    """Adam on a subset of parameters; keeps and restores the best step.

    Every parameter keeps requires_grad=True and the subset is chosen only by what
    Adam is given. Switching requires_grad on and off between stages breaks under
    torch.compile: the graph traced in the pose-only stage is reused in the next stage,
    so the re-enabled parameters silently get no gradient and never move."""
    learning_rate_multiplier = learning_rate_multiplier or {}
    groups = []
    for name, parameter in optimiser.named_parameters():
        parameter.requires_grad_(True)
        if name in trainable and name not in optimiser.frozen:
            learning_rate = BASE_LEARNING_RATE.get(name, 2e-3) * learning_rate_multiplier.get(name, 1.0)
            groups.append({"params": [parameter], "lr": learning_rate})
    if not groups or steps <= 0:
        return None
    adam = torch.optim.Adam(groups)
    names = [name for name, _ in optimiser.named_parameters()]
    best_parameters, best_loss = None, float("inf")
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)  # all parameters, including ones Adam does not own
        loss, logs = optimiser.compute_losses(optimiser.forward())
        loss = loss.mean()
        if torch.isnan(loss):
            print(f"[{tag}] nan loss at step {step}, stopping stage")
            break
        loss.backward()
        adam.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_parameters = {name: parameter.detach().clone() for name, parameter in optimiser.named_parameters()}
        if log_every and step % log_every == 0:
            terms = " ".join(f"{key}={value.mean().item():.4f}" for key, value in logs.items())
            print(f"[{tag}] step {step:4d} loss {loss.item():.4f} {terms}")
    with torch.no_grad():
        parameters = dict(optimiser.named_parameters())
        for name in names:
            parameters[name].copy_(best_parameters[name])
    return best_loss


@torch.no_grad()
def evaluate(optimiser: ConsistentSQOptimization) -> dict:
    _, logs = optimiser.compute_losses(optimiser.forward())
    return {key: float(value.mean()) for key, value in logs.items()}


# --------------------------------------------------------------- transfer ---

@torch.no_grad()
def surface_labels(optimiser: ConsistentSQOptimization) -> np.ndarray:
    """Owner of each tracked surface point = the existing primitive with the lowest signed distance."""
    distances = optimiser.surface_distances()[0]          # (primitives, 4096)
    distances[~optimiser.exist_mask[0]] = float("inf")
    return torch.argmin(distances, dim=0).cpu().numpy()


def kabsch(source: np.ndarray, target: np.ndarray):
    """Rotation and translation minimising ||rotation @ source + translation - target||
    (rows are points). Also returns the singular values, to detect line-like point sets."""
    source_centre, target_centre = source.mean(0), target.mean(0)
    covariance = (source - source_centre).T @ (target - target_centre)
    U, singular_values, Vt = np.linalg.svd(covariance)
    reflection = np.sign(np.linalg.det(Vt.T @ U.T))
    rotation = Vt.T @ np.diag([1.0, 1.0, reflection]) @ U.T
    return rotation, target_centre - rotation @ source_centre, singular_values


def transfer_by_procrustes(handler: PredictionHandler, labels: np.ndarray, source_points: np.ndarray,
                           target_points: np.ndarray, min_points: int = 30) -> dict:
    """Move every existing primitive of a 1-item handler (in place, world units) by the rigid
    motion of its own surface points, source_points -> target_points.

    Primitives owning too few points, or points that are nearly on a line, borrow the surface
    points nearest their centre instead. Tapering and bending live in the primitive's own
    frame, so they move with it."""
    points_used = {}
    for primitive in np.flatnonzero(np.asarray(handler.exist[0]).reshape(-1) > 0.5):
        own = np.flatnonzero(labels == primitive)
        rotation = None
        if len(own) >= min_points:
            rotation, translation, singular_values = kabsch(source_points[own], target_points[own])
            if singular_values[1] < 1e-3 * singular_values[0]:  # line-like support
                rotation = None
        if rotation is None:
            distance_to_centre = np.linalg.norm(source_points - handler.translation[0, primitive], axis=1)
            own = np.argsort(distance_to_centre)[:max(min_points, 4 * len(own))]
            rotation, translation, _ = kabsch(source_points[own], target_points[own])
        handler.rotation[0, primitive] = rotation @ handler.rotation[0, primitive]
        handler.translation[0, primitive] = rotation @ handler.translation[0, primitive] + translation
        points_used[int(primitive)] = len(own)
    return points_used
