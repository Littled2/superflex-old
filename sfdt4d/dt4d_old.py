"""Reading DeformingThings4D .anime files, and the points used for fitting and scoring.

DT4D keeps the mesh topology fixed across frames: frame 0 stores vertices and faces,
and every later frame stores per-vertex offsets relative to frame 0. So a surface point
defined by (face, barycentric coordinates) on frame 0 is the same point of the body on
every frame, which gives exact correspondence between frames for free.
"""
from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from scipy import ndimage


# ---------------------------------------------------------------- loading ---

@dataclass
class Animation:
    base_vertices: np.ndarray  # (vertices, 3) frame 0
    faces: np.ndarray          # (faces, 3)
    offsets: np.ndarray        # (frames, vertices, 3); offsets[0] is zero

    @property
    def n_frames(self) -> int:
        return self.offsets.shape[0]

    def frame(self, frame: int) -> np.ndarray:
        return (self.base_vertices + self.offsets[frame]).astype(np.float32)


def read_anime(path: str) -> Animation:
    """Read a DT4D .anime file (y-up, as SuperFlex expects)."""
    with open(path, "rb") as file:
        n_frames, n_vertices, n_faces = (int(x) for x in np.fromfile(file, dtype=np.int32, count=3))
        base_vertices = np.fromfile(file, dtype=np.float32, count=n_vertices * 3).reshape(n_vertices, 3)
        faces = np.fromfile(file, dtype=np.int32, count=n_faces * 3).reshape(n_faces, 3)
        offsets = np.fromfile(file, dtype=np.float32, count=-1)
    if offsets.size != (n_frames - 1) * n_vertices * 3:
        raise ValueError(f"{path}: expected {(n_frames - 1) * n_vertices * 3} offset values, got {offsets.size}")
    offsets = offsets.reshape(n_frames - 1, n_vertices, 3)
    offsets = np.concatenate([np.zeros((1, n_vertices, 3), np.float32), offsets], axis=0)
    return Animation(base_vertices, faces.astype(np.int64), offsets)


# ---------------------------------------------------------- tracked points ---

@dataclass
class TrackedPoints:
    """Surface points defined on the mesh (face + barycentric coordinates), so the same
    points of the body can be placed on any frame."""
    face_idx: np.ndarray     # (points,)
    bary: np.ndarray         # (points, 3) barycentric coordinates

    def points(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        triangles = vertices[faces[self.face_idx]]                      # (points, 3, 3)
        return np.einsum("kj,kjd->kd", self.bary, triangles).astype(np.float32)


def farthest_point_sampling(points: np.ndarray, count: int, device: str = "cpu", seed: int = 0) -> np.ndarray:
    """Indices of `count` points spread evenly over `points` (each one the farthest from those chosen so far)."""
    points = torch.as_tensor(points, dtype=torch.float32, device=device)
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.empty(count, dtype=torch.long, device=device)
    chosen[0] = int(torch.randint(points.shape[0], (1,), generator=generator))
    distance_to_chosen = torch.full((points.shape[0],), float("inf"), device=device)
    for i in range(1, count):
        distance_to_chosen = torch.minimum(distance_to_chosen, ((points - points[chosen[i - 1]]) ** 2).sum(-1))
        chosen[i] = torch.argmax(distance_to_chosen)
    return chosen.cpu().numpy()


def sample_tracked_points(vertices: np.ndarray, faces: np.ndarray, device: str = "cpu", seed: int = 0,
                          candidates: int = 100_000, count: int = 4096) -> TrackedPoints:
    """100,000 random surface points on frame 0, thinned to 4,096 evenly spread ones (as in
    SuperFlex's demo), kept as (face, barycentric) so they can be placed on any frame."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    points, face_idx = trimesh.sample.sample_surface(mesh, candidates, seed=seed)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face_idx], points)
    keep = farthest_point_sampling(points, count, device=device, seed=seed)
    return TrackedPoints(face_idx[keep], bary[keep].astype(np.float32))


# ------------------------------------------------------ inside/outside points ---

def inside_outside_points(vertices: np.ndarray, faces: np.ndarray, seed: int = 0, seal_voxels: int = 3,
                          count: int = 100_000):
    """Random points in a box around the mesh, each marked inside or outside the body
    (for the IoU loss and the IoU score). Nyana's recipe: DT4D meshes are often split into
    open pieces whose inside cannot be filled, so the voxelised surface is thickened by
    `seal_voxels` to close the gaps, filled, and then thinned back."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    centre = mesh.bounding_box.centroid
    largest_extent = float(np.max(mesh.extents))
    half_size = largest_extent * 1.1 / 2
    points = np.random.default_rng(seed).uniform(centre - half_size, centre + half_size, (count, 3)).astype(np.float32)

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


def normalisation_from(points: np.ndarray):
    """Centre and size from frame 0's tracked points, used for every frame."""
    centre = points.mean(0)
    size = max(2.0 * float(np.abs(points - centre).max()), 1e-4)
    return centre.astype(np.float32), np.float32(size)
