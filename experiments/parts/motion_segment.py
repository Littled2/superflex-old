"""Motion-based part discovery (Stage C prototype): which surface points move together rigidly?

Points on the same rigid body part keep their mutual distances over the whole animation.
DT4D gives exact correspondence, so we can measure that directly:

  1. trajectories of the 4,096 shared surface points (same sampling as run_dt4d.py, seed 0)
  2. k-nearest-neighbour graph on frame 0
  3. edge weight = exp(-v_ij / tau), v_ij = variance over time of |p_i(t) - p_j(t)|,
     divided by the squared mean distance (so it does not depend on the animal's size)
  4. spectral clustering into K parts (K from the eigengap if --k 0)

Outputs in --out: labels.npy, summary.json (cluster sizes, rigidity residual per cluster, and
how network primitives map onto motion clusters if --run is given), and parts.png (points
coloured by cluster on frame 0 and on the frame of largest motion, from three views).

  python experiments/parts/motion_segment.py --anime <seq.anime> --out ~/results/parts/<seq> [--k 0] [--run <run_dir>]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from sfdt4d.dt4d import read_anime, sample_shared_surface  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
           "#4bb8d6", "#a35a00", "#7d7d7d", "#b30059"]


def rigidity_affinity(P, knn):
    """P (T, N, 3) trajectories -> sparse symmetric affinity on a frame-0 kNN graph."""
    T, N, _ = P.shape
    _, nbr = cKDTree(P[0]).query(P[0], k=knn + 1)
    i = np.repeat(np.arange(N), knn)
    j = nbr[:, 1:].reshape(-1)
    d = np.linalg.norm(P[:, i] - P[:, j], axis=-1)            # (T, E) pair distances over time
    v = d.var(0) / np.maximum(d.mean(0), 1e-9) ** 2            # relative distance variance
    tau = max(float(np.median(v)), 1e-12)
    w = np.exp(-v / tau)
    W = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(N, N)).tocsr()
    W.sum_duplicates()
    return W, tau


def spectral(W, k_max, k):
    """Normalised-Laplacian spectral embedding; K from the eigengap when k == 0."""
    L = laplacian(W, normed=True)
    vals, vecs = eigsh(L, k=k_max + 1, sigma=-1e-3, which="LM")
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    if k <= 0:  # relative eigengap: largest jump lambda_{i+1} / lambda_i (i >= 1), so K >= 2
        lam = np.maximum(vals, 0) + 1e-6
        ratios = lam[2:k_max + 1] / lam[1:k_max]
        k = int(np.argmax(ratios) + 2)
    emb = vecs[:, :k]
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    from sklearn.cluster import KMeans
    labels = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(emb)
    return labels, k, vals[:k_max + 1]


def kabsch_residual(A, B):
    """RMS residual of the best rigid fit A -> B (rows are points)."""
    ma, mb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return float(np.sqrt((((A - ma) @ R.T + mb - B) ** 2).sum(1).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anime", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=0, help="number of parts (0 = choose from the eigengap)")
    ap.add_argument("--k-max", type=int, default=12)
    ap.add_argument("--knn", type=int, default=16)
    ap.add_argument("--up", default="y")
    ap.add_argument("--run", default=None, help="a run folder with labels.npy, to compare with the network's primitives")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    anime = read_anime(a.anime, up=a.up)
    samples = sample_shared_surface(anime.frame(0), anime.faces, device="cpu", seed=0)
    P = np.stack([samples.points(anime.frame(t), anime.faces) for t in range(anime.n_frames)]).astype(np.float64)
    scale = float(np.ptp(P[0], axis=0).max())

    W, tau = rigidity_affinity(P, a.knn)
    labels, k, eig = spectral(W, a.k_max, a.k)
    np.save(os.path.join(a.out, "labels.npy"), labels)

    clusters = []
    for c in range(k):
        sel = labels == c
        res = [kabsch_residual(P[0, sel], P[t, sel]) / scale for t in range(anime.n_frames)] if sel.sum() >= 4 else [np.nan]
        clusters.append({"cluster": c, "points": int(sel.sum()), "rigid_residual_mean": float(np.nanmean(res)),
                         "rigid_residual_max": float(np.nanmax(res))})
    whole = float(np.mean([kabsch_residual(P[0], P[t]) / scale for t in range(anime.n_frames)]))
    summary = {"anime": a.anime, "frames": int(anime.n_frames), "k": k, "k_chosen_by": "eigengap" if a.k <= 0 else "user",
               "eigenvalues": [float(x) for x in eig], "tau": tau, "whole_body_rigid_residual": whole, "clusters": clusters}

    if a.run and os.path.exists(os.path.join(a.run, "labels.npy")):
        net = np.load(os.path.join(a.run, "labels.npy"))
        table = {int(p): {int(c): int(((net == p) & (labels == c)).sum()) for c in range(k) if ((net == p) & (labels == c)).any()}
                 for p in np.unique(net)}
        summary["network_primitives_vs_motion_clusters"] = table
        summary["network_primitives_spanning_several_clusters"] = [
            p for p, row in table.items() if sum(n for n in row.values() if n >= 0.2 * sum(row.values())) < sum(row.values())
            and sum(1 for n in row.values() if n >= 0.2 * sum(row.values())) > 1]
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)

    # picture: frame 0 and the frame that moved most, three views each
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t_far = int(np.argmax([np.linalg.norm(P[t] - P[0], axis=1).mean() for t in range(anime.n_frames)]))
    cols = [PALETTE[c % len(PALETTE)] for c in labels]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), dpi=120)
    views = [(0, 1, "front (x-y)"), (2, 1, "side (z-y)"), (0, 2, "top (x-z)")]
    for r, t in enumerate((0, t_far)):
        for c_, (u, v, name) in enumerate(views):
            ax = axes[r, c_]
            ax.scatter(P[t, :, u], P[t, :, v], c=cols, s=2, linewidths=0)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"frame {t} - {name}", fontsize=9)
    fig.suptitle(f"{os.path.basename(a.anime)}: {k} motion clusters (whole-body rigid residual {whole:.3f}, "
                 f"mean per-part {np.nanmean([c['rigid_residual_mean'] for c in clusters]):.3f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "parts.png"))
    print(f"{k} parts; whole-body residual {whole:.4f}; per-part mean residual "
          f"{np.nanmean([c['rigid_residual_mean'] for c in clusters]):.4f} -> {a.out}")


if __name__ == "__main__":
    main()
