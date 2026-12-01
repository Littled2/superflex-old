import os
from types import SimpleNamespace

import numpy as np
import torch

from superflex.optimization import SuperQOptimization
from superflex.utils.predictions_handler import PredictionHandler

from omegaconf import OmegaConf
from superflex.superflex import SuperFlex

from superflex.data.dataloader import normalize_points, denormalize_outdict



def load_model(checkpoint_dir, device, checkpoint_file_name="checkpoint.pt"):
    """
    Loads a model from a checkpont file

    """

    # Load config file
    conf = OmegaConf.load(os.path.join(checkpoint_dir, "config.yaml"))

    # Load model data from checkpoint
    checkpoint = torch.load(os.path.join(checkpoint_dir, checkpoint_file_name), map_location=device)

    # Import model & state and move to device
    model = SuperFlex(conf.superflex).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    return model.eval()


@torch.no_grad()
def get_predictions(model, points, device, name):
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



def single_handler(source, index, device, model):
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

        object.__setattr__(self, "fixed_normalisation", normalisation)  # needed by normalize(), called by the parent

        as_tensor = lambda array, dtype=torch.float32: [torch.as_tensor(array, dtype=dtype, device=device)]
        config = SimpleNamespace(tapering=True, bending=True, reorient=False, pruning=False, w_sdf=1.0, w_bbox=1.0, w_overlap=1.0)
        super().__init__(handler, indices=[0], device=device, cfg=config, external_data={"points": as_tensor(surface_points), "points_iou": as_tensor(volume_points), "occupancies": as_tensor(occupancy, torch.bool)})

        