"""Choose bases.best_e2 / bases.best_e3 from finished runs, with a fixed rule.

  python experiments/pick_best.py e2 --root RESULTS           # print the choice
  python experiments/pick_best.py e2 --root RESULTS --write   # also edit grid.yaml
  python experiments/pick_best.py e3 --root RESULTS --write   # sets best_e3 + adds E4 leave-one-out runs

Rule (the same as experiments/README.md):
  * eligible: mean Chamfer-L1 at most 5% worse than the reference
    (e2: e0_b3_current; e3: e3_base)
  * among eligible runs, pick the one with the best consistency = lowest rank sum over
    (label stability, higher better; translation jitter and rotation jitter, lower better)
  * the reference itself competes, so if nothing beats it, the base stays unchanged
For e3 the rule is applied separately to each regulariser (pose, dtemp, dx); every
regulariser whose best weight beats e3_base is added to best_e3.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = os.path.join(ROOT, "experiments", "grid.yaml")
CONSISTENCY = [("label_stability_mean", -1), ("jitter_trans_mean", 1), ("jitter_rot_deg_mean", 1)]
REGULARISERS = {"pose": "--w-pose-anchor", "dtemp": "--w-deform-temporal", "dx": "--w-deform-x",
                "l1d": "--w-deform-l1"}


def load(root, name):
    p = os.path.join(root, name, "metrics.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))["summary"]


def flags_of(root, name):
    """The run_dt4d.py flags a finished run used, from its wall.json."""
    w = json.load(open(os.path.join(root, name, "wall.json")))["argv"]
    out, skip = [], {"--anime", "--out"}
    i = 0
    while i < len(w):
        if w[i] in skip:
            i += 2
        elif w[i] == "--eval":
            i += 1
        else:
            out.append(w[i]); i += 1
    return out


def choose(root, ref, candidates, tol=0.05):
    rows = {n: load(root, n) for n in [ref] + candidates}
    missing = [n for n, s in rows.items() if s is None]
    if ref in missing:
        sys.exit(f"reference run {ref} has no metrics.json under {root}")
    rows = {n: s for n, s in rows.items() if s is not None}
    cd_ref = rows[ref]["chamfer_l1_mean"]
    eligible = {n: s for n, s in rows.items() if s["chamfer_l1_mean"] <= (1 + tol) * cd_ref}
    ranks = {n: 0.0 for n in eligible}
    for key, sign in CONSISTENCY:
        val = {n: sign * eligible[n].get(key, sign * float("inf")) for n in eligible}
        for n in eligible:  # tied values share the average rank
            below = sum(v < val[n] for v in val.values())
            equal = sum(v == val[n] for v in val.values())
            ranks[n] += below + (equal - 1) / 2
    best = min(ranks, key=lambda n: (ranks[n], eligible[n]["chamfer_l1_mean"]))
    print(f"reference {ref}: CD {cd_ref:.4f}")
    for n, s in sorted(rows.items(), key=lambda kv: kv[0]):
        tag = "BEST" if n == best else ("eligible" if n in eligible else "CD too high")
        print(f"  {n:22s} CD {s['chamfer_l1_mean']:.4f} ({100 * (s['chamfer_l1_mean'] / cd_ref - 1):+5.1f}%)  "
              f"stab {s.get('label_stability_mean', float('nan')):.3f}  "
              f"jit {s.get('jitter_trans_mean', float('nan')):.4f} / {s.get('jitter_rot_deg_mean', float('nan')):.2f}deg"
              f"  rank {ranks.get(n, '-')}  [{tag}]")
    if missing:
        print(f"  (not finished, ignored: {', '.join(missing)})")
    return best


def set_base(text, key, flags):
    line = f"  {key}: {json.dumps(flags)}"
    new, n = re.subn(rf"^  {key}:.*$", line, text, flags=re.M)
    if n != 1:
        sys.exit(f"could not find bases.{key} in grid.yaml")
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["e2", "e3"])
    p.add_argument("--root", required=True, help="results root (the --out-root given to run_grid.py)")
    p.add_argument("--write", action="store_true", help="edit experiments/grid.yaml")
    a = p.parse_args()
    text = open(GRID, encoding="utf-8").read()

    if a.stage == "e2":
        e2 = re.findall(r"name: (e2_\w+)", text)
        best = choose(a.root, "e0_b3_current", e2)
        flags = [] if best == "e0_b3_current" else flags_of(a.root, best)
        flags = [f for f in flags if f not in ("--seed",)]
        print(f"\nbest_e2 = {json.dumps(flags)}   (from {best})")
        if a.write:
            text = set_base(text, "best_e2", flags)
    else:
        base_flags = json.loads(re.search(r"^  best_e2: (.*)$", text, re.M).group(1))
        flags, used = list(base_flags), []
        for short, flag in REGULARISERS.items():
            cands = re.findall(rf"name: (e3_{short}[\d.]+)", text)
            print(f"\n== {flag}")
            best = choose(a.root, "e3_base", cands)
            if best != "e3_base":
                w = best[len(f"e3_{short}"):]
                flags += [flag, w]
                used.append((short, flag))
        print(f"\nbest_e3 = {json.dumps(flags)}")
        if a.write:
            text = set_base(text, "best_e3", flags)
            for short, flag in used:
                name = f"e4_minus_{short}"
                if not re.search(rf"^\s*- \{{name: {name},", text, re.M):  # ignore commented examples
                    run = f"  - {{name: {name}, group: E4, base: best_e3, flags: [\"{flag}\", \"0\"]}}\n"
                    text = text.replace("  - {name: e4_best_s0,", run + "  - {name: e4_best_s0,", 1)
                    print(f"added leave-one-out run {name}")
    if a.write:
        open(GRID, "w", encoding="utf-8").write(text)
        print(f"wrote {GRID}")


if __name__ == "__main__":
    main()
