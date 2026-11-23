"""Run groups of experiments from grid.yaml, resumably.

  python experiments/run_grid.py --anime /path/bearVGG_Jump1.anime --groups E0
  python experiments/run_grid.py --anime ... --groups E2 E3 --out-root /content/drive/MyDrive/sf_exp
  python experiments/run_grid.py --anime ... --only e0_b3_current --dry-run

A run whose folder already has metrics.json is skipped, so re-running after a
Colab disconnect continues where it stopped. Each run's stdout goes to
<out>/log.txt and its wall time to <out>/wall.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_grid(path):
    with open(path) as f:
        g = yaml.safe_load(f)
    for r in g["runs"]:
        if r["base"] not in g["bases"]:
            raise ValueError(f"{r['name']}: unknown base {r['base']!r}")
    return g


def run_argv(grid, run, anime, out, extra):
    return (["--anime", anime, "--out", out, "--eval"]
            + [str(x) for x in grid["bases"][run["base"]]] + [str(x) for x in run["flags"]] + extra)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--anime", required=True)
    p.add_argument("--grid", default=os.path.join(ROOT, "experiments", "grid.yaml"))
    p.add_argument("--groups", nargs="*", default=[], help="e.g. E0 E1 (default: all)")
    p.add_argument("--only", nargs="*", default=[], help="run names to run (overrides --groups)")
    p.add_argument("--out-root", default=os.path.join(ROOT, "results", "exp"))
    p.add_argument("--extra", default="", help="extra run_dt4d.py flags for every run, e.g. \"--device cpu\"")
    p.add_argument("--force", action="store_true", help="re-run even if metrics.json exists")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = p.parse_args()

    grid = load_grid(a.grid)
    runs = grid["runs"]
    if a.only:
        runs = [r for r in runs if r["name"] in a.only]
    elif a.groups:
        runs = [r for r in runs if r["group"] in a.groups]
    if not runs:
        sys.exit("no runs selected")
    extra = a.extra.split()

    failed = []
    for i, r in enumerate(runs, 1):
        out = os.path.join(a.out_root, r["name"])
        if os.path.exists(os.path.join(out, "metrics.json")) and not a.force:
            print(f"[{i}/{len(runs)}] {r['name']}: done, skipping")
            continue
        cmd = [sys.executable, os.path.join(ROOT, "run_dt4d.py")] + run_argv(grid, r, a.anime, out, extra)
        print(f"[{i}/{len(runs)}] {r['name']}: {' '.join(cmd[2:])}")
        if a.dry_run:
            continue
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        with open(os.path.join(out, "log.txt"), "w") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                if line.startswith(("frame", "X fitted", "done", "evaluating", "Traceback")) or "Error" in line:
                    print("   " + line.rstrip())
            proc.wait()
        wall = time.time() - t0
        with open(os.path.join(out, "wall.json"), "w") as f:
            json.dump({"name": r["name"], "group": r["group"], "seconds": wall, "returncode": proc.returncode,
                       "argv": cmd[2:]}, f, indent=2)
        if proc.returncode != 0:
            failed.append(r["name"])
            print(f"   FAILED (exit {proc.returncode}), see {os.path.join(out, 'log.txt')}")
        else:
            print(f"   ok in {wall / 60:.1f} min")
    if failed:
        sys.exit(f"failed runs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
