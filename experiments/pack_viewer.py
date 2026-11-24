"""Pack finished runs into compact files for the browser animation viewer.

  python experiments/pack_viewer.py --root ~/results/exp --anime <bear.anime> --out ~/viewer_data [--res 20]

Writes, base64-encoded as .txt (the artifact host serves text, not raw binary):
  mesh.b64.txt         GT mesh: uint16 faces once, then int16 vertices per frame
  run_<name>.b64.txt   per frame: u8 n_prims, u8 slots[n], pad to even, int16 verts (n * res^2 * 3)
  meta.json            quantisation, template faces for one primitive, per-run metrics and file offsets
"""
import argparse
import base64
import glob
import json
import os

import numpy as np

from sfdt4d.dt4d import read_anime
from superflex.utils.predictions_handler import PredictionHandler

PER_FRAME_KEYS = ["chamfer_l1", "f1", "iou", "label_stability", "jitter_trans", "jitter_rot_deg",
                  "taper_abs", "bend_abs", "n_primitives"]


def template_faces(N):
    """Triangles of one res x res superquadric grid, as built by PredictionHandler._superquadric_mesh."""
    dummy = PredictionHandler.__new__(PredictionHandler)
    _, f = dummy._superquadric_mesh(np.ones(3), np.ones(2), np.eye(3), np.zeros(3), np.zeros(2), np.zeros(6), N)
    return f.astype(np.int64)


def prim_vertices(h, N):
    """[(slot, (N*N, 3) vertices)] for the existing primitives of item 0."""
    out = []
    for p in np.flatnonzero(np.asarray(h.exist[0]).reshape(-1) > 0.5):
        v, _ = h._superquadric_mesh(h.scale[0, p], h.exponents[0, p], h.rotation[0, p], h.translation[0, p],
                                    h.tapering[0, p], h.bending[0, p], N)
        out.append((int(p), v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--anime", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=20)
    ap.add_argument("--stride", type=int, default=1, help="keep every n-th frame (keeps long sequences small)")
    ap.add_argument("--chunk-mb", type=float, default=0, help="split the GT mesh into files of about this size (0 = one file)")
    ap.add_argument("--runs", nargs="*", default=None, help="default: every run with metrics.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    N = a.res
    anime = read_anime(a.anime)
    sel = list(range(0, anime.n_frames, a.stride))
    nf = len(sel)
    gt = [anime.frame(t) for t in sel]
    index = {t: k for k, t in enumerate(sel)}  # original frame id -> viewer frame index

    runs = a.runs or sorted(os.path.basename(os.path.dirname(m)) for m in glob.glob(f"{a.root}/*/metrics.json"))
    loaded = {}
    for r in runs:
        files = sorted(glob.glob(f"{a.root}/{r}/frame_*.npz"))
        loaded[r] = {index[t]: prim_vertices(PredictionHandler.from_npz(f), N) for f in files
                     if (t := int(os.path.basename(f)[6:10])) in index}

    allv = np.concatenate(gt + [v for fr in loaded.values() for ps in fr.values() for _, v in ps])
    lo, hi = allv.min(0), allv.max(0)
    ctr = (lo + hi) / 2
    half = float((hi - lo).max() / 2) * 1.001
    q = lambda v: np.clip(np.round((v - ctr) / half * 32767), -32767, 32767).astype("<i2")

    faces = anime.faces.astype("<u2")
    assert len(gt[0]) < 65536
    chunks = None
    if a.chunk_mb > 0:  # hosts that cap file size: faces in one file, vertices split by frame range
        open(f"{a.out}/mesh_faces.b64.txt", "w").write(base64.b64encode(faces.tobytes()).decode())
        per = max(1, int(a.chunk_mb * 1e6 * 3 / 4 // (len(gt[0]) * 6)))  # frames per chunk after base64
        chunks = []
        for i, first in enumerate(range(0, len(gt), per)):
            part = gt[first:first + per]
            fn = f"mesh_{i:02d}.b64.txt"
            open(f"{a.out}/{fn}", "w").write(base64.b64encode(b"".join(q(v).tobytes() for v in part)).decode())
            chunks.append({"file": fn, "first": first, "count": len(part)})
    else:
        blob = faces.tobytes() + b"".join(q(v).tobytes() for v in gt)
        open(f"{a.out}/mesh.b64.txt", "w").write(base64.b64encode(blob).decode())

    meta = {"n_frames": nf, "frame_ids": sel, "center": ctr.tolist(), "half": half, "res": N,
            "mesh": {"nv": int(len(gt[0])), "nf": int(len(faces)), **({"faces_file": "mesh_faces.b64.txt", "chunks": chunks} if chunks else {})},
            "template_faces": template_faces(N).reshape(-1).tolist(), "runs": {}}
    for r in runs:
        m = json.load(open(f"{a.root}/{r}/metrics.json"))
        wall = f"{a.root}/{r}/wall.json"
        argv = json.load(open(wall)).get("argv", []) if os.path.exists(wall) else []
        flags = [x for i, x in enumerate(argv) if not (x in ("--anime", "--out", "--eval")
                 or (i > 0 and argv[i - 1] in ("--anime", "--out")))]
        buf, frames = bytearray(), []
        for t in sorted(loaded[r]):
            ps = loaded[r][t]
            frames.append({"t": t, "off": len(buf), "n": len(ps)})
            head = bytes([len(ps)] + [s for s, _ in ps])
            buf += head + (b"\0" if len(head) % 2 else b"")
            for _, v in ps:
                buf += q(v).tobytes()
        open(f"{a.out}/run_{r}.b64.txt", "w").write(base64.b64encode(bytes(buf)).decode())
        pf = m["per_frame"]
        meta["runs"][r] = {"frames": frames, "flags": flags, "summary": m["summary"],
                           "per_frame": {k: [pf.get(str(sel[t]), pf.get(sel[t], {})).get(k) for t in sorted(loaded[r])]
                                         for k in PER_FRAME_KEYS}}
        print(f"{r}: {len(frames)} frames, {len(buf) / 1e6:.2f} MB")
    json.dump(meta, open(f"{a.out}/meta.json", "w"))
    print(f"-> {a.out}: {len(runs)} runs")


if __name__ == "__main__":
    main()
