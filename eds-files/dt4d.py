from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from scipy import ndimage


@dataclass
class Animation:
    """
    Class to handle .anime files

    """

    base_vertices: np.ndarray  # (vertices, 3) frame 0
    faces: np.ndarray          # (faces, 3)
    offsets: np.ndarray        # (frames, vertices, 3); offsets[0] is zero

    @property
    def n_frames(self) -> int:
        return self.offsets.shape[0]

    def frame(self, frame: int) -> np.ndarray:
        return (self.base_vertices + self.offsets[frame]).astype(np.float32)


def read_anime(path):
    """
    Reads a file from the dataset and ensures it is in the correct orientation
    
    """

    with open(path, "rb") as file:
        
        # Extract the number of frames, vertices, and faces
        n_frames, n_vertices, n_faces = (int(x) for x in np.fromfile(file, dtype=np.int32, count=3))

        # Extract the base vertices, faces, and offsets
        base_vertices = np.fromfile(file, dtype=np.float32, count=n_vertices * 3).reshape(n_vertices, 3)
        faces = np.fromfile(file, dtype=np.int32, count=n_faces * 3).reshape(n_faces, 3)

        offsets = np.fromfile(file, dtype=np.float32, count=-1)

        # Ensure the offsets are in the correct shape, throw error otherwise
        if offsets.size != (n_frames - 1) * n_vertices * 3:
            raise ValueError(f"{path}: expected {(n_frames - 1) * n_vertices * 3} offset values, got {offsets.size}")
        
        offsets = offsets.reshape(n_frames - 1, n_vertices, 3)

        # Add a zero offset for the first frame to ensure base vertices are used for the first frame
        offsets = np.concatenate([np.zeros((1, n_vertices, 3), np.float32), offsets], axis=0)

        return Animation(base_vertices, faces.astype(np.int64), offsets)


@dataclass
class TrackedPoints:
    """
    Class to handle points on the mesh tracked between frames

    """

    face_idx: np.ndarray
    coordinates: np.ndarray # Barycentric coordinates

    def points(self, vertices, faces):
        """
        Returns the points on the mesh given the vertices and faces

        """

        triangles = vertices[faces[self.face_idx]]
        return np.einsum("kj,kjd->kd", self.coordinates, triangles).astype(np.float32)


def farthest_point_sampling(points, count, device="cpu", seed=0):
    """
    Select "count" points such that each selected is as far as possible from the last one selected

    """

    # Convert points to a PyTorch tensor
    points = torch.as_tensor(points, dtype=torch.float32, device=device)

    # Initialize a random number generator with the given seed
    generator = torch.Generator().manual_seed(seed)

    # Define an empty tensor to hold selected point indices
    chosen = torch.empty(count, dtype=torch.long, device=device)

    # Select a random point
    chosen[0] = int(torch.randint(points.shape[0], (1,), generator=generator))

    # Compute distance to all other points
    distance_to_all_others = torch.full((points.shape[0],), float("inf"), device=device)

    # Repeat until count points have been selected
    for i in range(1, count):
        distance_to_all_others = torch.minimum(distance_to_all_others, ((points - points[chosen[i - 1]]) ** 2).sum(-1))

        # Select index of max distance
        chosen[i] = torch.argmax(distance_to_all_others)

    return chosen.cpu().numpy()
        
        





def sample_tracked_points(vertices, faces, count=4096, candidates=100_000, device="cpu", seed=0):
    """
    Samples 100,000 points on the mesh using farthest point sampling

    """

    # Define the mesh
    mesh = trimesh.Trimesh(vertices, faces, process=False)

    # Sample points on the mesh
    points, face_idx = trimesh.sample.sample_surface(mesh, candidates, seed=seed)

    # Get the barycentric coordinates of the sampled points
    coordinates = trimesh.triangles.points_to_barycentric(mesh.triangles[face_idx], points)

    # Select which points to keep
    keep_idxs = farthest_point_sampling(points, count, device=device, seed=seed)

    return TrackedPoints(face_idx[keep_idxs], coordinates[keep_idxs].astype(np.float32))



def inside_outside_points(vertices, faces, seed=0, seal_voxels=3, count=100_000):
    """
    Selects random points around the mesh and marks as inside or outside the shape

    """

    # Define the mesh
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    
    center = mesh.bounding_box.centroid
    largest_extent = float(np.max(mesh.extents))
    half_size = largest_extent * 1.1 / 2

    # Generate random poitns around the mesh
    points = np.random.default_rng(seed).uniform(center - half_size, center + half_size, (count, 3)).astype(np.float32)

    # voxelise the mesh and cover any holes
    voxel_size = largest_extent * 1.1 / 100
    surface = mesh.voxelized(pitch=voxel_size)
    padding = seal_voxels + 2

    grid = np.pad(surface.matrix, padding)
    grid = ndimage.binary_dilation(grid, iterations=seal_voxels)
    grid = ndimage.binary_fill_holes(grid)
    grid = ndimage.binary_erosion(grid, iterations=seal_voxels)
    transform = surface.transform.copy()
    transform[:3, 3] -= padding * voxel_size
    inside = trimesh.voxel.VoxelGrid(grid, transform=transform).is_filled(points)

    return points, inside.astype(bool)


def normalisation_from(points):
    """
    Returns a transform that normalises the points to fit in a unit cube

    """

    # Compute center and size of the points
    center = points.mean(axis=0)
    size = max(2.0 * float(np.abs(points - center).max()), 1e-4)

    return center.astype(np.float32), np.float32(size)