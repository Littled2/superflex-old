"""Reading DeformingThings4D .anime files and sampling corresponding points.

DT4D keeps the mesh topology fixed across frames: frame 0 stores vertices and
faces, every later frame stores per-vertex offsets *relative to frame 0*
(see anime_renderer.py in the DT4D repo: verts = vert_data + offset_data[fid]).
So a surface point defined by (face index, barycentric coords) on frame 0 is
the same material point on every frame -> exact correspondence for free.
"""
from dataclasses import dataclass

import numpy as np
import torch
import trimesh


# ---------------------------------------------------------------- loading ---

@dataclass
class Anime:
    verts0: np.ndarray    # (nv, 3) canonical frame
    faces: np.ndarray     # (nt, 3)
    offsets: np.ndarray   # (nf, nv, 3), offsets[0] == 0

    @property
    def n_frames(self) -> int:
        return self.offsets.shape[0]

    def frame(self, t: int) -> np.ndarray:
        return (self.verts0 + self.offsets[t]).astype(np.float32)


def _up_rotation(up: str) -> np.ndarray:
    """Rotation taking the dataset's up axis to +Y (SuperFlex is trained y-up)."""
    if up == "y":
        return np.eye(3, dtype=np.float32)
    if up == "z":  # z-up -> y-up: rotate -90 deg about x
        return np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
    raise ValueError(f"up must be 'y' or 'z', got {up!r}")


def read_anime(path: str, up: str = "y") -> Anime:
    with open(path, "rb") as f:
        nf, nv, nt = (int(x) for x in np.fromfile(f, dtype=np.int32, count=3))
        verts0 = np.fromfile(f, dtype=np.float32, count=nv * 3).reshape(nv, 3)
        faces = np.fromfile(f, dtype=np.int32, count=nt * 3).reshape(nt, 3)
        offsets = np.fromfile(f, dtype=np.float32, count=-1)
    if offsets.size != (nf - 1) * nv * 3:
        raise ValueError(f"{path}: expected {(nf - 1) * nv * 3} offset floats, got {offsets.size}")
    offsets = offsets.reshape(nf - 1, nv, 3)
    offsets = np.concatenate([np.zeros((1, nv, 3), np.float32), offsets], axis=0)

    R = _up_rotation(up)
    return Anime(verts0 @ R.T, faces.astype(np.int64), offsets @ R.T)


# --------------------------------------------------------------- sampling ---

@dataclass
class SurfaceSamples:
    """Surface points defined on the mesh, so they can be re-evaluated per frame."""
    face_idx: np.ndarray  # (K,)
    bary: np.ndarray      # (K, 3)

    def points(self, verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
        tri = verts[faces[self.face_idx]]                # (K, 3, 3)
        return np.einsum("kj,kjd->kd", self.bary, tri).astype(np.float32)


def farthest_point_sampling(points: np.ndarray, k: int, device: str = "cpu", seed: int = 0) -> np.ndarray:
    """Plain FPS; returns indices. Runs on GPU if available (4096 of 100k is fast)."""
    pts = torch.as_tensor(points, dtype=torch.float32, device=device)
    n = pts.shape[0]
    g = torch.Generator().manual_seed(seed)
    idx = torch.empty(k, dtype=torch.long, device=device)
    idx[0] = int(torch.randint(n, (1,), generator=g))
    dist = torch.full((n,), float("inf"), device=device)
    for i in range(1, k):
        dist = torch.minimum(dist, ((pts - pts[idx[i - 1]]) ** 2).sum(-1))
        idx[i] = torch.argmax(dist)
    return idx.cpu().numpy()


def sample_shared_surface(verts: np.ndarray, faces: np.ndarray, n_dense: int = 100_000,
                          n_out: int = 4096, device: str = "cpu", seed: int = 0) -> SurfaceSamples:
    """Sample on the reference frame (like demo_optimization: dense + FPS to 4096),
    but keep (face, barycentric) so the *same* points can be placed on any frame."""
    mesh = trimesh.Trimesh(verts, faces, process=False)
    pts, face_idx = trimesh.sample.sample_surface(mesh, n_dense, seed=seed)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face_idx], pts)
    keep = farthest_point_sampling(pts, n_out, device=device, seed=seed)
    return SurfaceSamples(face_idx[keep], bary[keep].astype(np.float32))


def volume_points(verts: np.ndarray, faces: np.ndarray, n: int = 100_000, seed: int = 0, seal: int = 0):
    """Volume points + occupancy for the IoU loss, same recipe as demo_optimization.py.

    DT4D meshes are not always watertight; voxelise + fill is robust to that but
    approximate (pitch = 1/100 of the padded extent).

    seal > 0 (Nyana's fix, from her dt4d_data.py): many DT4D meshes are split into
    open pieces that .fill() cannot fill, so thicken the voxelised surface by `seal`
    voxels to close gaps, fill the inside, then shrink back. seal=0 keeps the
    original behaviour."""
    mesh = trimesh.Trimesh(verts, faces, process=False)
    center = mesh.bounding_box.centroid
    max_extent = float(np.max(mesh.extents))
    half = max_extent * 1.1 / 2
    rng = np.random.default_rng(seed)
    pts = rng.uniform(center - half, center + half, (n, 3)).astype(np.float32)
    pitch = max_extent * 1.1 / 100
    if seal <= 0:
        occ = mesh.voxelized(pitch=pitch).fill().is_filled(pts)
    else:
        from scipy import ndimage
        surface = mesh.voxelized(pitch=pitch)
        pad = seal + 2
        grid = np.pad(surface.matrix, pad)
        grid = ndimage.binary_dilation(grid, iterations=seal)
        grid = ndimage.binary_fill_holes(grid)
        grid = ndimage.binary_erosion(grid, iterations=seal)
        transform = surface.transform.copy()
        transform[:3, 3] -= pad * pitch
        occ = trimesh.voxel.VoxelGrid(grid, transform=transform).is_filled(pts)
    return pts, occ.astype(bool)


def normalization_from(points: np.ndarray):
    """Centre/scale used for *every* frame (taken from the reference frame)."""
    t = points.mean(0)
    s = max(2.0 * float(np.abs(points - t).max()), 1e-4)
    return t.astype(np.float32), np.float32(s)
