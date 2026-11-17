"""Synthetic articulated .anime (two boxes, the second swings 90 deg) + a rough
initial PredictionHandler npz standing in for the network prediction."""
import sys
import numpy as np
import trimesh

out_anime, out_npz = sys.argv[1], sys.argv[2]
N_SLOTS, NF = 16, 10

a = trimesh.creation.box(extents=[0.2, 0.6, 0.2]); a.apply_translation([0, 0.3, 0])  # upper "arm", y in [0,0.6]
b = trimesh.creation.box(extents=[0.2, 0.5, 0.2]); b.apply_translation([0, 0.85, 0])  # forearm y in [0.6,1.1]
a = a.subdivide().subdivide(); b = b.subdivide().subdivide()
verts = np.concatenate([a.vertices, b.vertices]).astype(np.float32)
faces = np.concatenate([a.faces, b.faces + len(a.vertices)]).astype(np.int32)
is_b = np.arange(len(verts)) >= len(a.vertices)

joint = np.array([0, 0.6, 0], np.float32)
offsets = []
for f in range(1, NF):
    th = np.deg2rad(90 * f / (NF - 1))
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]], np.float32)
    v = verts.copy()
    v[is_b] = (verts[is_b] - joint) @ R.T + joint
    offsets.append(v - verts)
offsets = np.stack(offsets).astype(np.float32)

with open(out_anime, "wb") as fh:
    np.array([NF, len(verts), len(faces)], np.int32).tofile(fh)
    verts.tofile(fh); faces.tofile(fh); offsets.tofile(fh)

# rough initial primitives (as if from the network): slot 3 and slot 7 exist
P = N_SLOTS
d = dict(names=np.array(["X"]), pc=np.zeros((1, 4096, 3), np.float32),
         assign_matrix=np.full((1, 4096, P), 1 / P, np.float32),
         scale=np.full((1, P, 3), 0.05, np.float32), rotation=np.tile(np.eye(3), (1, P, 1, 1)).astype(np.float32),
         translation=np.zeros((1, P, 3), np.float32), exponents=np.full((1, P, 2), 1.0, np.float32),
         exist=np.zeros((1, P), np.float32), tapering=np.zeros((1, P, 2), np.float32),
         bending=np.zeros((1, P, 6), np.float32))
d["exist"][0, [3, 7]] = 1
d["scale"][0, 3] = [0.09, 0.27, 0.11]; d["translation"][0, 3] = [0.01, 0.32, 0.0]
d["scale"][0, 7] = [0.11, 0.22, 0.09]; d["translation"][0, 7] = [0.0, 0.83, 0.01]
d["exponents"][0, [3, 7]] = 0.5
np.savez_compressed(out_npz, **d)
print("wrote", out_anime, out_npz, verts.shape, faces.shape)
