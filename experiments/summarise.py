"""Collect metrics.json from every run under a results root into one table + plots.

  python experiments/summarise.py --root results/exp
  python experiments/summarise.py --root results/exp --groups E2 --ref e0_b3_current

Writes <root>/summary.csv, <root>/summary.md and <root>/plots/<group>_*.png.
"""
import argparse
import csv
import json
import os
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (column, metrics.json summary key, format)
COLUMNS = [
    ("CD mean", "chamfer_l1_mean", "{:.4f}"),
    ("CD worst", "chamfer_l1_worst", "{:.4f}"),
    ("worst @", "chamfer_l1_worst_frame", "{:d}"),
    ("F1 mean", "f1_mean", "{:.3f}"),
    ("IoU mean", "iou_mean", "{:.3f}"),
    ("stability", "label_stability_mean", "{:.3f}"),
    ("jitter t", "jitter_trans_mean", "{:.4f}"),
    ("jitter rot°", "jitter_rot_deg_mean", "{:.2f}"),
    ("bend accel", "bend_accel_mean", "{:.4f}"),
    ("taper accel", "taper_accel_mean", "{:.4f}"),
    ("|bend|", "bend_abs_mean", "{:.3f}"),
    ("|taper|", "taper_abs_mean", "{:.3f}"),
]
# validated categorical palette (dataviz reference instance), used in fixed order
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def collect(root):
    rows = []
    for mpath in sorted(glob(os.path.join(root, "*", "metrics.json"))):
        d = os.path.dirname(mpath)
        m = json.load(open(mpath))
        wall = json.load(open(os.path.join(d, "wall.json"))) if os.path.exists(os.path.join(d, "wall.json")) else {}
        rep = json.load(open(os.path.join(d, "report.json"))) if os.path.exists(os.path.join(d, "report.json")) else {}
        drift = [f.get("max_rel_scale_diff") for f in rep.get("frames", {}).values() if "max_rel_scale_diff" in f]
        rows.append({"name": os.path.basename(d), "group": wall.get("group", ""), "summary": m["summary"],
                     "per_frame": {int(k): v for k, v in m["per_frame"].items()},
                     "minutes": wall.get("seconds", rep.get("seconds_total", float("nan"))) / 60,
                     "scale_drift": max(drift) if drift else None})
    return rows


def fmt(fmt_str, v):
    if v is None:
        return "–"
    try:
        return fmt_str.format(v)
    except (ValueError, TypeError):
        return str(v)


def write_tables(rows, root, ref):
    head = ["run", "group"] + [c for c, _, _ in COLUMNS] + ["max scale drift", "minutes"]
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "group"] + [k for _, k, _ in COLUMNS] + ["max_scale_drift", "minutes"])
        for r in rows:
            w.writerow([r["name"], r["group"]] + [r["summary"].get(k, "") for _, k, _ in COLUMNS]
                       + [r["scale_drift"] if r["scale_drift"] is not None else "", f"{r['minutes']:.1f}"])
    ref_cd = next((r["summary"]["chamfer_l1_mean"] for r in rows if r["name"] == ref), None)
    lines = ["| " + " | ".join(head + (["CD vs ref"] if ref_cd else [])) + " |",
             "|" + "---|" * (len(head) + (1 if ref_cd else 0))]
    for r in rows:
        cells = [r["name"], r["group"]] + [fmt(f, r["summary"].get(k)) for _, k, f in COLUMNS]
        cells += [fmt("{:.2e}", r["scale_drift"]), f"{r['minutes']:.1f}"]
        if ref_cd:
            cells.append(f"{100 * (r['summary']['chamfer_l1_mean'] / ref_cd - 1):+.1f}%")
        lines.append("| " + " | ".join(cells) + " |")
    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot_group(rows, group, root, ref, metrics=(("chamfer_l1", "Chamfer-L1 (normalised units)"),
                                                ("label_stability", "Label stability"))):
    sel = [r for r in rows if r["group"] == group]
    ref_row = next((r for r in rows if r["name"] == ref), None)
    if ref_row is not None and ref_row not in sel:
        sel = [ref_row] + sel
    if len(sel) > len(PALETTE):  # keep the reference + the best by mean Chamfer
        rest = sorted([r for r in sel if r is not ref_row], key=lambda r: r["summary"]["chamfer_l1_mean"])
        sel = ([ref_row] if ref_row else []) + rest[:len(PALETTE) - (1 if ref_row else 0)]
    os.makedirs(os.path.join(root, "plots"), exist_ok=True)
    for key, label in metrics:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
        plotted = 0
        for i, r in enumerate(sel):
            pts = sorted((t, m[key]) for t, m in r["per_frame"].items() if key in m)
            if not pts:
                continue
            ax.plot(*zip(*pts), color=PALETTE[i], lw=2 if r is not ref_row else 1.5,
                    ls="--" if r is ref_row else "-", label=r["name"])
            plotted += 1
        if not plotted:
            plt.close(fig)
            continue
        ax.set_xlabel("frame"); ax.set_ylabel(label); ax.set_title(f"{group}: {label} per frame")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7, frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(root, "plots", f"{group}_{key}.png"))
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="results/exp")
    p.add_argument("--groups", nargs="*", default=None)
    p.add_argument("--ref", default="e0_b3_current", help="run every group is compared against")
    a = p.parse_args()
    rows = collect(a.root)
    if a.groups:
        rows = [r for r in rows if r["group"] in a.groups or r["name"] == a.ref]
    if not rows:
        raise SystemExit(f"no metrics.json under {a.root}")
    write_tables(rows, a.root, a.ref)
    for g in sorted({r["group"] for r in rows if r["group"]}):
        plot_group(rows, g, a.root, a.ref)
    print(f"-> {a.root}/summary.md, summary.csv, plots/")


if __name__ == "__main__":
    main()
