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
    p.add_argument("--gpus", default=None,
                   help="comma list of GPU ids to run on in parallel, e.g. 0,1,2,3 (default: one run at a time)")
    p.add_argument("--per-gpu", type=int, default=1, help="concurrent runs per GPU (with --gpus)")
    p.add_argument("--threads", type=int, default=2, help="CPU threads per run (OMP/MKL), with --gpus")
    p.add_argument("--skip-busy", type=int, default=1000,
                   help="with --gpus: leave out GPUs already using more than this many MiB")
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

    todo = []
    for r in runs:
        out = os.path.join(a.out_root, r["name"])
        if os.path.exists(os.path.join(out, "metrics.json")) and not a.force:
            print(f"{r['name']}: done, skipping")
            continue
        cmd = [sys.executable, os.path.join(ROOT, "run_dt4d.py")] + run_argv(grid, r, a.anime, out, extra)
        print(f"{r['name']}: {' '.join(cmd[2:])}")
        todo.append((r, out, cmd))
    if a.dry_run or not todo:
        return

    slots = [None]  # None = inherit the environment, one run at a time
    if a.gpus:
        gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
        busy = busy_gpus(a.skip_busy)
        if busy & set(gpus):
            print(f"leaving out GPUs already in use by someone else: {sorted(busy & set(gpus))}")
        gpus = [g for g in gpus if g not in busy]
        if not gpus:
            sys.exit("no free GPUs")
        slots = [g for g in gpus for _ in range(a.per_gpu)]
        print(f"running {len(todo)} runs on GPUs {gpus}, {a.per_gpu} per GPU ({len(slots)} at a time)")

    failed, running = [], {}  # slot index -> (run, out, proc, logfile, t0)
    free = list(range(len(slots)))
    while todo or running:
        while todo and free:
            k = free.pop(0)
            r, out, cmd = todo.pop(0)
            os.makedirs(out, exist_ok=True)
            env = dict(os.environ)
            if slots[k] is not None:
                env.update(CUDA_VISIBLE_DEVICES=slots[k], OMP_NUM_THREADS=str(a.threads),
                           MKL_NUM_THREADS=str(a.threads))
            log = open(os.path.join(out, "log.txt"), "w")
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True, env=env)
            running[k] = (r, out, cmd, proc, log, time.time())
            where = f" on GPU {slots[k]}" if slots[k] is not None else ""
            print(f"[{time.strftime('%H:%M:%S')}] start {r['name']}{where}", flush=True)
        time.sleep(5)
        for k in list(running):
            r, out, cmd, proc, log, t0 = running[k]
            if proc.poll() is None:
                continue
            log.close()
            wall = time.time() - t0
            with open(os.path.join(out, "wall.json"), "w") as f:
                json.dump({"name": r["name"], "group": r["group"], "seconds": wall,
                           "returncode": proc.returncode, "gpu": slots[k], "argv": cmd[2:]}, f, indent=2)
            status = "ok" if proc.returncode == 0 else f"FAILED (exit {proc.returncode}), see {out}/log.txt"
            print(f"[{time.strftime('%H:%M:%S')}] {status}: {r['name']} in {wall / 60:.1f} min", flush=True)
            if proc.returncode != 0:
                failed.append(r["name"])
            del running[k]
            free.append(k)
    if failed:
        sys.exit(f"failed runs: {', '.join(failed)}")


def busy_gpus(threshold_mib):
    """GPU ids with more than threshold_mib in use when we start (someone else's jobs)."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {i.strip() for i, m in (l.split(",") for l in q.strip().splitlines()) if float(m) > threshold_mib}


if __name__ == "__main__":
    main()
