import os
from types import SimpleNamespace

import numpy as np
import torch

from superflex.optimization import SuperQOptimization
from superflex.utils.predictions_handler import PredictionHandler

from omegaconf import OmegaConf
from superflex.superflex import SuperFlex

from superflex.data.dataloader import normalize_points, denormalize_outdict

HANDLER_KEYS = ["assign_matrix", "scale", "rotation", "translation", "exponents",
                "exist", "tapering", "bending"]
POSE = ("translation", "raw_rotation")
DEFORMATION = ("raw_tapering", "raw_bending")
SHAPE = ("raw_scale", "raw_exponents")
BASE_LEARNING_RATE = {"raw_scale": 2e-2, "raw_exponents": 1e-2, "raw_tapering": 7e-3, "raw_bending": 6e-3}

def load_model(checkpoint_dir, device, checkpoint_file_name="ckpt.pt"):
    """
    Loads a model from a checkpont file

    """

    # Load config file
    conf = OmegaConf.load(os.path.join(checkpoint_dir, "config.yaml"))

    # Load model data from checkpoint
    checkpoint = torch.load(os.path.join(checkpoint_dir, checkpoint_file_name), map_location=device, weights_only = False)

    # Import model & state and move to device
    model = SuperFlex(conf.superflex).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    return model.eval()


@torch.no_grad()
def get_predictions(model, points, device, name = "frame_0"):
    """
    Run inference on a single point cloud

    """

    # Normalise the points. Save center and scale for denormalisation
    normalised_points, centre, scale = normalize_points(points.astype(np.float32))

    # Run the model on the normalised points
    output = model(torch.from_numpy(normalised_points).float()[None].to(device))

    # Move the output to the CPU
    output = {key: (value.cpu() if torch.is_tensor(value) else value) for key, value in output.items()}

    # Denormalise the output
    output = denormalize_outdict(output, np.array([centre]), np.array([scale]))

    # Return output as a PredictionHandler
    return PredictionHandler.from_outdict(output, torch.from_numpy(points)[None], [name])    



def single_handler(source, index, points, name):
    """
    Copy one item of a handler to a fresh 1-item handler

    """

    data = {key: np.array(getattr(source, key)[index:index + 1], copy=True) for key in HANDLER_KEYS}
    data["names"] = np.array([name])
    data["pc"] = points[None].astype(np.float32)
    handler = PredictionHandler(data)
    handler.colors = source.colors
    return handler



class ConsistentSQOptimization(SuperQOptimization):
    """
    SuperFlex's optimiser changed so each frame keeps the same primatives

    """

    def __init__(self, handler, surface_points, volume_points, occupancy, normalisation, labels=None, label_weight=1.0, fix_shape=False, shape=None, pose_anchor_weight=0.0, device="cuda"):

        # Check there's the right number of points in the shape
        assert surface_points.shape == (4096, 3) and volume_points.shape == (100_000, 3), "SuperQOptimization hard-codes 100k volume + 4096 surface points"

        # 
        object.__setattr__(self, "fixed_normalisation", normalisation)

        # Create a config
        config = SimpleNamespace(tapering=True, bending=True, reorient=False, pruning=False, w_sdf=1.0, w_bbox=1.0, w_overlap=1.0)

        # 
        external_data = {
            "points":      [torch.as_tensor(surface_points, dtype=torch.float32, device=device)],
            "points_iou":  [torch.as_tensor(volume_points,  dtype=torch.float32, device=device)],
            "occupancies": [torch.as_tensor(occupancy,      dtype=torch.bool,    device=device)],
        }
        super().__init__(handler, indices=[0], device=device, cfg=config, external_data=external_data)

        self.label_weight = label_weight
        self.labels = None if labels is None else torch.as_tensor(labels, dtype=torch.long, device=device)

        if shape is not None:
            with torch.no_grad():
                self.raw_scale.copy_(shape["raw_scale"].to(device))
                self.raw_exponents.copy_(shape["raw_exponents"].to(device))

        if fix_shape:
            self.frozen = set(SHAPE) | {"raw_tapering"}
        else:
            self.frozen = set()

        self.pose_anchor_weight = pose_anchor_weight
        with torch.no_grad():
            self.start_translation = self.translation.detach().clone()
            self.start_rotation = self.rotation().detach().clone()

    def normalize(self):
        """
        Normalise points and superquadratics to the same coordinate frame

        """

        # 
        centre, scale = self.fixed_normalisation
        batch_size = self.points.shape[0]

        # Comute the center
        centre = torch.as_tensor(centre, dtype=torch.float32, device=self.device).view(1, 3).expand(batch_size, 3)

        # Compute the scale
        scale = torch.full((batch_size,), float(scale), device=self.device)

        # Normalise the points
        self.points = (self.points - centre[:, None]) / scale.view(-1, 1, 1)


        self.normalization_translation, self.normalization_scale = centre, scale


        with torch.no_grad():
            
            # Normalise the superquadratics
            self.translation.data = (self.translation.data - centre[:, None]) / scale.view(-1, 1, 1)

            new_scale = self.scale() / scale.view(-1, 1, 1)
            self.raw_scale.data = torch.log(torch.clamp(new_scale - self.minS, min=1e-6))
            
        return centre, scale


    def surface_distances(self):
        """
        Returns the signed distance from every surface point to every primative
        
        """

        # Extract surface points only (no internal points)
        surface = self.points[:, self.M_points_iou:].transpose(1, 2).contiguous()

        # Compute & return the signed distances
        return self.sdf_batch(surface)

    def mean_over_primitives(self, values):
        """
        Compute the mean of the 
        """


        exists = self.exist_mask.float()
        return (values * exists).sum(1) / exists.sum(1).clamp(min=1)

    def compute_losses(self, forward_output):
        """
        measure loss from primitive drive
        """

        # Compute losses
        loss, logs = super().compute_losses(forward_output)
        #how far did it move from translation during optimization?
        if self.pose_anchor_weight > 0: 
            distance = (((self.translation - self.start_translation) ** 2).sum(-1)
                        + ((self.rotation() - self.start_rotation) ** 2).sum((-1, -2)))
            pose_anchor_loss = self.mean_over_primitives(distance)
            loss = loss + self.pose_anchor_weight * pose_anchor_loss
            logs["pose_anchor"] = pose_anchor_loss


        #trying to stop primitive drift from original points to other points
        #how far from original
        if self.labels is not None and self.label_weight > 0:
            #temporal consistency
            distances = self.surface_distances()
            own_labels = self.labels.view(1, 1, -1).expand(distances.shape[0], 1, -1)
            own_distance = distances.gather(1, own_labels).squeeze(1)
            label_loss = own_distance.abs().mean(dim=1)
            loss = loss + self.label_weight * label_loss
            logs["label"] = label_loss
        return loss, logs
    
    def update_handler(self, denormalize=True, compute_meshes=False):
        """
        Updates the handler with superquadratic params from the frame self.indices[0]
        
        """

        # Get the handler & parameters
        handler, index = self.pred_handler, self.indices[0]

        # Find the primative slot we are using
        exists = self.exist_mask[0].cpu().numpy()

        # If denormalize set to true, set scale & centre accordingly
        scale = float(self.normalization_scale[0]) if denormalize else 1.0
        centre = self.normalization_translation[0].detach().cpu().numpy() if denormalize else 0.0
        
        # apply only to primitives we're using
        existing = lambda tensor: tensor[0][exists].detach().cpu().numpy()

        # Update the handler
        handler.scale[index][exists] = existing(self.scale()) * scale
        handler.translation[index][exists] = existing(self.translation) * scale + centre
        handler.exponents[index][exists] = existing(self.exponents())
        handler.rotation[index][exists] = existing(self.rotation())
        handler.tapering[index][exists] = existing(self.tapering())

        curvature, angle = self.bending()
        handler.bending[index][exists] = existing(torch.stack([curvature / scale, angle], dim=-1).flatten(start_dim=2)) #fix superflex miss
        
        if compute_meshes:
            return handler, [handler.get_mesh(index, resolution=30)]
        return handler

def run_stage(optimiser: ConsistentSQOptimization, trainable, steps, learning_rate_multiplier = None, log_every = 0, tag = ""):
    
    if learning_rate_multiplier is None:
        learning_rate_multiplier = {}

    groups = []

    # For each parameter, set learning rate
    for name, parameter in optimiser.named_parameters():

        parameter.requires_grad_(True)

        if name in trainable and name not in optimiser.frozen:
            learning_rate = BASE_LEARNING_RATE.get(name, 2e-3) * learning_rate_multiplier.get(name, 1.0)
            groups.append({"params": [parameter], "lr": learning_rate})

    if not groups or steps <= 0:
        return None

    # Set the optimiser (use Adam)
    adam = torch.optim.Adam(groups)

    # Get parameter names
    names = [name for name, _ in optimiser.named_parameters()]
    
    # Initialise best param & loss values
    best_parameters, best_loss = None, float("inf")

    # For each step, 
    for step in range(steps):

        optimiser.zero_grad(set_to_none=True)  # all parameters, including ones Adam does not own

        # Compute loss
        loss, logs = optimiser.compute_losses(optimiser.forward())
        loss = loss.mean()

        if torch.isnan(loss):
            print(f"[{tag}] nan loss at step {step}, stopping stage")
            break

        # Run backprop
        loss.backward()

        adam.step()

        # If this is the best loss, update best variables
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_parameters = {name: parameter.detach().clone() for name, parameter in optimiser.named_parameters()}

        # Output to log
        if log_every and step % log_every == 0:
            terms = " ".join(f"{key}={value.mean().item():.4f}" for key, value in logs.items())
            print(f"[{tag}] step {step:4d} loss {loss.item():.4f} {terms}")

    
    with torch.no_grad():

        # Save best parameters
        parameters = dict(optimiser.named_parameters())

        for name in names:
            parameters[name].copy_(best_parameters[name])

    return best_loss

@torch.no_grad()
def evaluate(optimiser):
    """
    Runs forward pass of the optimiser and returns loss & scalars

    """

    # Run forward pass
    _, logs = optimiser.compute_losses(optimiser.forward())

    # Return a dict of parameters
    return {key: float(value.mean()) for key, value in logs.items()}



#move fit from frame to fram


@torch.no_grad()
def surface_labels(optimiser: ConsistentSQOptimization) -> np.ndarray:
    """
    Associate points with primitives
    """
    distances = optimiser.surface_distances()[0] #signed distance from our shapes to each tracked point
    distances[~optimiser.exist_mask[0]] = float("inf") #don't want to use unused slots (set it to infinity)
    return torch.argmin(distances, dim=0).cpu().numpy() #associate points with closest primitive

def kabsch(source: np.ndarray, target: np.ndarray):
    """
    moving primitives from frame to frame without deforming them
    kabsch algorithm
    """
    source_centre, target_centre = source.mean(0), target.mean(0) #center of each primitive for each frame (for moving)
    covariance = (source - source_centre).T @ (target - target_centre) #association measure
    U, singular_values, Vt = np.linalg.svd(covariance) #find rotation parts
    reflection = np.sign(np.linalg.det(Vt.T @ U.T)) #in case of reflection fix it
    rotation = Vt.T @ np.diag([1.0, 1.0, reflection]) @ U.T #final rotation
    return rotation, target_centre - rotation @ source_centre, singular_values #do move

def transfer_by_procrustes(handler, labels, source_points, target_points, min_points=30):
    
    points_used = {}

    # Loop over each usefuol primative
    for primitive in np.flatnonzero(np.asarray(handler.exist[0]).reshape(-1) > 0.5):

        # Get the label for this primative
        own = np.flatnonzero(labels == primitive)

        rotation = None

        if len(own) >= min_points:

            # Compute the rotation & translation of this primative from source to target
            rotation, translation, singular_values = kabsch(source_points[own], target_points[own])

            if singular_values[1] < 1e-3 * singular_values[0]:  # line-like support
                rotation = None
            
        if rotation is None:
            
            # Compute dist to center of point
            distance_to_centre = np.linalg.norm(source_points - handler.translation[0, primitive], axis=1)

            # Get label of new point
            own = np.argsort(distance_to_centre)[:max(min_points, 4 * len(own))]

            # Compute the rotation & translation of this primative from source to target
            rotation, translation, _ = kabsch(source_points[own], target_points[own])

        # Set the rotation & translation of the handler
        handler.rotation[0, primitive] = rotation @ handler.rotation[0, primitive]
        handler.translation[0, primitive] = rotation @ handler.translation[0, primitive] + translation

        points_used[int(primitive)] = len(own)

    return points_used
