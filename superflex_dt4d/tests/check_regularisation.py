"""CPU checks for the constraint / regulariser flags and the metrics, on the synthetic arm.

  TORCHDYNAMO_DISABLE=1 python superflex_dt4d/tests/check_regularisation.py <workdir> [--orig <old checkout>]

With --orig (a checkout of the code before these changes), the default flags must
reproduce the old report.json exactly. Needs no GPU, checkpoint or DT4D data.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
FAST = ["--stride", "3", "--device", "cpu", "--iters-x", "150", "--iters-pose", "60", "--iters-full", "120"]
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def run(code_root, work, name, flags):
    out = os.path.join(work, name)
    cmd = [sys.executable, os.path.join(code_root, "run_dt4d.py"), "--anime", os.path.join(work, "arm.anime"),
           "--init-npz", os.path.join(work, "init.npz"), "--out", out] + FAST + flags
    env = dict(os.environ, TORCHDYNAMO_DISABLE="1", PYTHONPATH=code_root)
    p = subprocess.run(cmd, cwd=code_root, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f"{name} failed")
    return out


def frames(out):
    from superflex.utils.predictions_handler import PredictionHandler
    fs = sorted(f for f in os.listdir(out) if f.startswith("frame_") and f.endswith(".npz"))
    return {int(f[6:10]): PredictionHandler.from_npz(os.path.join(out, f)) for f in fs}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work")
    p.add_argument("--orig", default=None, help="checkout of the code before the changes")
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "superflex_dt4d", "tests", "make_synthetic.py"),
                    os.path.join(a.work, "arm.anime"), os.path.join(a.work, "init.npz")], check=True)

    print("1. default flags reproduce the old code")
    new = run(ROOT, a.work, "default", ["--eval", "--eval-mesh-res", "60"])
    rep_new = json.load(open(os.path.join(new, "report.json")))
    if a.orig:
        old = run(a.orig, a.work, "orig", [])
        rep_old = json.load(open(os.path.join(old, "report.json")))
        diffs = []
        for t, m in rep_old["frames"].items():
            for k, v in m.items():
                diffs.append(abs(v - rep_new["frames"][t][k]))
        check("report.json matches old code", max(diffs) < 1e-6, f"max abs diff {max(diffs):.2e}")
        h_old, h_new = frames(old), frames(new)
        pd = max(np.abs(getattr(h_old[t], k) - getattr(h_new[t], k)).max()
                 for t in h_old for k in ("scale", "translation", "rotation", "tapering", "bending"))
        check("saved primitives match old code", pd < 1e-6, f"max abs diff {pd:.2e}")
    else:
        print("  (skipped: no --orig given)")

    print("2. metrics")
    from sfdt4d.metrics import chamfer_fscore
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.5, 0.5, (5000, 3)); nrm = rng.normal(size=(5000, 3))
    m = chamfer_fscore(pts, nrm, pts, nrm)
    check("GT vs itself: Chamfer 0, F 1", m["chamfer_l1"] < 1e-12 and m["f1"] > 0.999, str(m))
    met = json.load(open(os.path.join(new, "metrics.json")))
    s = met["summary"]
    check("metrics.json written with all groups of metrics",
          all(k in s for k in ("chamfer_l1_mean", "f1_mean", "iou_mean", "label_stability_mean",
                               "jitter_trans_mean", "jitter_rot_deg_mean", "bend_accel_mean")))
    check("label stability high on the synthetic arm", s["label_stability_mean"] > 0.9,
          f"{s['label_stability_mean']:.3f}")
    check("Chamfer small (< 0.03 normalised)", s["chamfer_l1_mean"] < 0.03, f"{s['chamfer_l1_mean']:.4f}")
    check("IoU plausible (> 0.8)", s["iou_mean"] > 0.8, f"{s['iou_mean']:.3f}")
    check("new losses absent when weights are 0",
          not any(k in m_ for m_ in rep_new["frames"].values()
                  for k in ("pose_anchor", "deform_temporal", "deform_x")))

    print("3. soft regularisers are active and logged")
    reg = run(ROOT, a.work, "regs", ["--w-pose-anchor", "1", "--w-deform-temporal", "1", "--w-deform-x", "1"])
    rep = json.load(open(os.path.join(reg, "report.json")))
    later = [m_ for t, m_ in rep["frames"].items() if int(t) != rep["ref"]]
    check("pose_anchor / deform_temporal / deform_x logged on every later frame",
          all(all(k in m_ for k in ("pose_anchor", "deform_temporal", "deform_x")) for m_ in later))
    check("regularised fit still reasonable (IoU > 0.8)", min(m_["iou"] for m_ in later) > 0.8,
          f"min IoU {min(m_['iou'] for m_ in later):.3f}")

    print("4. hard constraints")
    frz = frames(run(ROOT, a.work, "freeze", ["--taper", "freeze-x", "--bend", "freeze-x"]))
    ref = min(frz)
    ex = np.asarray(frz[ref].exist[0]).reshape(-1) > 0.5
    dt = max(np.abs(h.tapering[0][ex] - frz[ref].tapering[0][ex]).max() for h in frz.values())
    db = max(np.abs(h.bending[0][ex] - frz[ref].bending[0][ex]).max() for h in frz.values())
    check("freeze-x: taper and bending equal X's on every frame", dt < 1e-5 and db < 1e-5,
          f"taper {dt:.1e}, bend {db:.1e}")

    single_out = run(ROOT, a.work, "single", ["--bend", "single"])
    sgl = frames(single_out)
    axis = np.array(json.load(open(os.path.join(single_out, "run_meta.json")))["bend_axis"])
    ref = min(sgl)
    worst_masked, moved_free = 0.0, 0.0
    for t, h in sgl.items():
        for k in np.flatnonzero(ex):
            for c in range(3):
                d = np.abs(h.bending[0][k, 2 * c:2 * c + 2] - sgl[ref].bending[0][k, 2 * c:2 * c + 2]).max()
                if c == axis[k]:
                    moved_free = max(moved_free, d)
                else:
                    worst_masked = max(worst_masked, d)
    # The masked raw parameters get zero gradient, but the exported curvature is
    # sigmoid(raw) / min_radius, and min_radius depends on the (free) tapering, so
    # tiny changes remain. 1e-3 is still ~1000x below what a free channel moves.
    check("single: the two masked bending channels stay at X's value", worst_masked < 1e-3,
          f"max change {worst_masked:.1e} (free channel moved {moved_free:.1e})")

    off = frames(run(ROOT, a.work, "off", ["--taper", "off", "--bend", "off"]))
    z = max(max(np.abs(h.tapering).max(), np.abs(h.bending).max()) for h in off.values())
    check("off: taper and bending exported as zero on all frames, X included", z == 0.0, f"max {z}")

    print("5. baseline preset")
    ini = run(ROOT, a.work, "initial", ["--preset", "initial"])
    meta = json.load(open(os.path.join(ini, "run_meta.json")))["args"]
    check("--preset initial sets transfer=none, intrinsics=none, w_label=0",
          meta["transfer"] == "none" and meta["intrinsics"] == "none" and meta["w_label"] == 0.0)
    rep = json.load(open(os.path.join(ini, "report.json")))
    check("initial preset: no label loss logged",
          not any("label" in m_ for m_ in rep["frames"].values()))

    n_fail = results.count(False)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
