"""Build report.html from template.html + results JSON (from final.sh).

  python make_report.py results.json template.html out_dir/report.html
"""
import html
import json
import statistics as st
import sys

D = json.load(open(sys.argv[1]))
T = open(sys.argv[2], encoding="utf-8").read()
OUT = sys.argv[3]
E = html.escape

LABELS = {
    "e0_edward_original": ("Original code (frozen-deformation bug)", "Edward's earlier run, re-scored. Because of the bug, only pose changed after frame 0."),
    "e0_b1_initial": ("Plain warm start", "Our first attempt: each frame starts from the previous fit. No Procrustes, no label loss, size and shape free."),
    "e0_b2_independent": ("Network on every frame", "SuperFlex decomposes each frame from scratch. No correspondence between frames, and the primitive count varies."),
    "e0_b3_current": ("Current method", "Procrustes transfer, label loss, frozen size and shape. Deformation now actually re-fitted every frame."),
    "e1_intr_none": ("Size and shape free", "Scale and exponents may change on every frame."),
    "e1_intr_soft1": ("Size and shape tied (w=1)", "L2 penalty pulling scale and exponents to frame 0's values."),
    "e1_intr_soft10": ("Size and shape tied (w=10)", "L2 penalty pulling scale and exponents to frame 0's values."),
    "e1_intr_soft100": ("Size and shape tied (w=100)", "L2 penalty pulling scale and exponents to frame 0's values."),
    "e3_base": ("Fixed taper, free bending, no regulariser", "Taper frozen at frame 0, bending free. No soft regulariser."),
    "e4_minus_pose": ("Combination without pose anchor", "Leave-one-out ablation."),
    "e4_minus_dtemp": ("Combination without temporal smoothness", "Leave-one-out ablation."),
    "e4_minus_dx": ("Combination without tie to frame 0", "Leave-one-out ablation."),
    "e4_minus_l1d": ("Combination without L1", "Leave-one-out ablation."),
    "e4_best_s0": ("Combination (seed 0)", "Taper frozen, bending free, pose anchor + temporal smoothness + tie to frame 0."),
    "e4_best_s1": ("Combination (seed 1)", "Same settings, different random seed."),
    "e4_best_s2": ("Combination (seed 2)", "Same settings, different random seed."),
    "e4_current_s1": ("Current method (seed 1)", "Current method, different random seed."),
    "e4_current_s2": ("Current method (seed 2)", "Current method, different random seed."),
}
MODE = {"on": "free", "off": "off", "frz": "frozen at frame 0", "full": "free (3 axes)", "single": "long axis only"}
for n in D:
    if n.startswith("e2_") and n not in LABELS:
        t, b = n[3:].split("_")
        LABELS[n] = (f"Taper {MODE[t[1:]]}, bend {MODE[b[1:]]}", "Hard constraint on which deformation parameters may change after frame 0.")
    if n.startswith("e3_") and n not in LABELS:
        for pre, name, what in (("pose", "pose anchor", "pull pose to its Procrustes estimate"),
                                ("dtemp", "temporal smoothness", "L2 on change in taper/bend from the previous frame"),
                                ("dx", "tie to frame 0", "L2 on taper/bend difference from frame 0"),
                                ("l1d", "L1 sparse change", "L1 on change in taper/bend from the previous frame")):
            if n.startswith("e3_" + pre):
                w = n[len("e3_" + pre):]
                LABELS[n] = (f"Fixed taper, free bending, {name} (w={w})", f"Taper frozen, bend free, plus {what}.")
label = lambda n: LABELS.get(n, (n, ""))[0]
GROUPS = {"e0": "Baselines", "e1": "Size and shape over time", "e2": "Deformation constraints",
          "e3": "Single regularisers", "e4": "Combination, seeds and ablation"}
RUNINFO = {n: {"label": label(n), "desc": LABELS.get(n, ("", ""))[1], "group": GROUPS.get(n.split("_")[0], "Other")} for n in D}


def g(n, k):
    return D.get(n, {}).get(k)


def f(v, p=4):
    return "–" if v is None else f"{v:.{p}f}"


def rel(v, ref, higher_better):
    if v is None or ref in (None, 0):
        return ""
    d = 100 * (v / ref - 1)
    if abs(d) < 0.5:
        return f' <span>({d:+.0f}%)</span>'
    good = (d > 0) == higher_better
    return f' <span class="{"better" if good else "worse"}">({d:+.0f}%)</span>'


COLS = [("Chamfer ↓", "chamfer_l1_mean", 4, False), ("F-score 1% ↑", "f1_mean", 3, True), ("IoU ↑", "iou_mean", 3, True),
        ("Stability ↑", "label_stability_mean", 3, True), ("Worst-frame stability ↑", "label_stability_worst", 3, True),
        ("Jitter t ↓", "jitter_trans_mean", 4, False), ("Jitter rot ↓", "jitter_rot_deg_mean", 2, False),
        ("Bend accel ↓", "bend_accel_mean", 3, False)]


def table(names, ref, extra=None, cls=None, cols=COLS):
    head = "<tr><th>Run</th>" + "".join(f"<th>{c}</th>" for c, *_ in cols) + ("".join(f"<th>{h}</th>" for h, _ in extra) if extra else "") + "</tr>"
    rows = []
    for n in names:
        if n not in D:
            continue
        c = (cls or {}).get(n, "ref" if n == ref else "")
        cells = []
        for _, k, p, hb in cols:
            v = g(n, k)
            suffix = "°" if k == "jitter_rot_deg_mean" and v is not None else ""
            cells.append(f'<td class="num">{f(v, p)}{suffix}{"" if n == ref else rel(v, g(ref, k), hb)}</td>')
        if extra:
            cells += [f'<td class="num">{fn(n)}</td>' for _, fn in extra]
        rows.append(f'<tr data-run="{E(n)}" class="{c}"><td>{E(label(n))}</td>{"".join(cells)}</tr>')
    return f'<div class="tablewrap"><table>{head}{"".join(rows)}</table></div>'


def ms(names, k):
    v = [g(n, k) for n in names if g(n, k) is not None]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)


best = [n for n in ("e4_best_s0", "e4_best_s1", "e4_best_s2") if n in D]
cur = [n for n in ("e0_b3_current", "e4_current_s1", "e4_current_s2") if n in D]
KEYS = [("chamfer_l1_mean", "Chamfer", 4, False), ("f1_mean", "F-score 1%", 3, True), ("label_stability_mean", "Stability", 3, True),
        ("label_stability_worst", "Worst-frame stability", 3, True), ("jitter_trans_mean", "Jitter t", 4, False),
        ("jitter_rot_deg_mean", "Jitter rot (°)", 2, False), ("bend_accel_mean", "Bend accel", 3, False)]
seed_rows = []
for k, name, p, hb in KEYS:
    (mb, sb), (mc, sc) = ms(best, k), ms(cur, k)
    d = "" if mb is None or not mc else rel(mb, mc, hb)
    seed_rows.append(f"<tr><td>{name}</td><td class='num'>{f(mc, p)} ± {f(sc, p)}</td><td class='num'>{f(mb, p)} ± {f(sb, p)}{d}</td></tr>")
seed_table = ("<div class='tablewrap'><table><tr><th>Metric (mean ± sd over 3 seeds)</th><th>Current method</th><th>Combined regularisers</th></tr>"
              + "".join(seed_rows) + "</table></div>")

mb = {k: ms(best, k)[0] for k, *_ in KEYS}
mc = {k: ms(cur, k)[0] for k, *_ in KEYS}
pct = lambda k: 100 * (mb[k] / mc[k] - 1) if mb.get(k) is not None and mc.get(k) else float("nan")
_bf = g("e4_best_s0", "flags") or []
best_flags = " ".join(x for i, x in enumerate(_bf) if x != "--seed" and not (i and _bf[i - 1] == "--seed"))

tiles = [
    ("Rotation jitter", f"{mb['jitter_rot_deg_mean']:.2f}°", f"vs {mc['jitter_rot_deg_mean']:.1f}° for the current method"),
    ("Label stability", f"{mb['label_stability_mean']:.3f}", f"vs {mc['label_stability_mean']:.3f}, within seed noise"),
    ("Chamfer-L1", f"{mb['chamfer_l1_mean']:.4f}", f"vs {mc['chamfer_l1_mean']:.4f} ({pct('chamfer_l1_mean'):+.1f}%)"),
    ("Bug fix alone", f"{100 * (g('e0_b3_current', 'chamfer_l1_mean') / g('e0_edward_original', 'chamfer_l1_mean') - 1):+.0f}%",
     "Chamfer, fixed vs original code"),
]
tiles_html = '<section class="tiles" aria-label="Headline numbers">' + "".join(
    f'<div class="tile"><span class="k">{E(k)}</span><span class="v">{E(v)}</span><span class="n">{E(n)}</span></div>' for k, v, n in tiles) + "</section>"

loo = [n for n in ("e4_minus_pose", "e4_minus_dtemp", "e4_minus_dx", "e4_minus_l1d") if n in D]

TOP = f"""
<header>
  <div class="eyebrow">DeformingThings4D · bearVGG_Jump1 · 51 frames · {len(D)} runs · 24 Nov 2026</div>
  <h1>Regularising one set of superquadrics across a jumping bear</h1>
  <p class="lede">We fit a single SuperFlex decomposition to frame 0 and re-fit it on every later frame. These experiments test which parameters should be constrained, and which regularisers keep the primitives consistent without losing fit to the ground-truth geometry.</p>
</header>
{tiles_html}
<div class="prose">
  <h2>Findings</h2>
  <ol>
    <li><b>The original code never re-fitted deformation after frame 0.</b> Under <code>torch.compile</code>, tapering, bending, scale and exponents silently got no gradient on later frames, so only pose moved. Fixing it improves fit on later frames by {abs(100 * (g('e0_b3_current', 'chamfer_l1_mean') / g('e0_edward_original', 'chamfer_l1_mean') - 1)):.0f}% in Chamfer (F-score {g('e0_edward_original', 'f1_mean'):.3f} → {g('e0_b3_current', 'f1_mean'):.3f}). All earlier results from <code>run_dt4d.py</code> had this bug.</li>
    <li><b>The primitives' size and shape do not need to change over time.</b> Letting scale and exponents vary freely changed them by up to {100 * g('e1_intr_none', 'max_scale_drift'):.0f}% with no fit gain (Chamfer {f(g('e1_intr_none', 'chamfer_l1_mean'))} vs {f(g('e0_b3_current', 'chamfer_l1_mean'))}). Freezing them, as the current method does, is justified.</li>
    <li><b>Bending is needed; tapering barely matters.</b> Switching bending off or freezing it costs 11–16% Chamfer. Tapering on, off or frozen makes almost no difference, so it can be frozen at frame 0 for free (the E2 winner).</li>
    <li><b>The pose anchor is the most effective regulariser.</b> Pulling each primitive's pose towards where its own surface points moved (Procrustes) cut rotation jitter from {g('e3_base', 'jitter_rot_deg_mean'):.1f}° to {g('e3_pose10', 'jitter_rot_deg_mean'):.2f}° per frame for only {100 * (g('e3_pose10', 'chamfer_l1_mean') / g('e3_base', 'chamfer_l1_mean') - 1):+.0f}% Chamfer.</li>
    <li><b>On their own, light L2 penalties on deformation help a little; stronger ones and L1 cost too much fit.</b> Temporal smoothness at 0.1 halved bending acceleration at no fit cost, and tying deformation to frame 0 at 0.1 gave the biggest single-run stability gain. At weight 1 or above, and for L1 at every weight tried, Chamfer rose by more than 5%.</li>
    <li><b>In combination, the pose anchor does almost all the work.</b> Over 3 seeds, the combination (<code>{E(best_flags)}</code>) cut rotation jitter from {mc['jitter_rot_deg_mean']:.1f}° to {mb['jitter_rot_deg_mean']:.2f}° on every seed, for {pct('chamfer_l1_mean'):+.1f}% Chamfer. The ablation shows that removing the pose anchor brings jitter back to {g('e4_minus_pose', 'jitter_rot_deg_mean'):.1f}°, while removing either deformation penalty changes nothing. The stability gain ({mc['label_stability_mean']:.3f} → {mb['label_stability_mean']:.3f}) is within the seed-to-seed spread of the current method, so it is not conclusive.</li>
    <li><b>Recommendation:</b> keep taper frozen and bending free, and add the pose anchor alone. Weight 1 gives {g('e3_pose1', 'jitter_rot_deg_mean'):.1f}° jitter for {100 * (g('e3_pose1', 'chamfer_l1_mean') / g('e3_base', 'chamfer_l1_mean') - 1):+.1f}% Chamfer, and weight 10 gives {g('e3_pose10', 'jitter_rot_deg_mean'):.2f}° for a few percent more. The deformation penalties can be dropped.</li>
  </ol>
</div>
<div class="prose"><h2>Watch the runs</h2>
<p>Pick any two runs to compare side by side. A is the current method and B the combined regularisers to start with. The coloured shapes are the primitives, and the grey ghost is the ground-truth bear. The jitter metric says the current method's primitives rotate about 9° per frame relative to their own points, against under half a degree with the pose anchor. Pause and step through frames to see it on the legs and head. The original-code run shows what the frozen-deformation bug looked like.</p></div>
"""

def drift(n):
    v = g(n, "max_scale_drift")
    return "–" if v is None else f"{100 * v:.0f}%"

def nprim(n):
    a, b = g(n, "n_prims_min"), g(n, "n_prims_max")
    return f"{a}" if a == b else f"{a}–{b}"

def mins(n):
    v = g(n, "minutes")
    return "–" if not v else f"{v:.0f}"

e2 = sorted([n for n in D if n.startswith("e2_")]) + ["e0_b3_current"]
e3 = ["e3_base"] + sorted(n for n in D if n.startswith("e3_") and n != "e3_base")
win = {"e2_tfrz_bfull": "win"}
for n in ("e3_pose10", "e3_dtemp0.1", "e3_dx0.1"):
    win[n] = "win"

BOTTOM = f"""
<div class="prose">
  <h2>Setup</h2>
  <p>Frame 0 is decomposed by the SuperFlex network into 6 primitives and refined. Every later frame keeps the same primitives. Each one is moved by Procrustes on its own surface points and then refined: pose first, then pose plus deformation. All runs use the same 4,096 corresponding surface points per frame. Frames are fitted in order, each starting from the previous one.</p>
  <h3>Metrics</h3>
  <ul>
    <li><b>Chamfer-L1, F-score at 1%, IoU</b> compare the primitives with the ground-truth bear mesh, using 100,000 fresh surface samples that were not used for fitting. Definitions are the same as SuperFlex's evaluation. Distances are in units of the bear's size at frame 0.</li>
    <li><b>Stability</b> is the share of surface points still nearest to the primitive that owned them on frame 0. <b>Worst-frame stability</b> is its minimum over the sequence.</li>
    <li><b>Jitter</b> is how far each primitive's frame-to-frame motion strays from the rigid (Kabsch) motion of its own points, as translation and rotation in degrees. <b>Bend accel</b> is the mean second difference of bending curvature over time, a measure of wobble.</li>
  </ul>
  <p>All numbers are means over frames 1–50. Percentages in the tables are relative to each table's highlighted reference row. A run "wins" if it improves consistency without worsening Chamfer by more than 5%.</p>
</div>

<div class="prose"><h2>E0 · Baselines</h2>
<p>The network on every frame fits best but has no correspondence: it uses between {nprim('e0_b2_independent')} primitives depending on the frame. The plain warm start also fits well, but its primitives grow and shrink by up to {drift('e0_b1_initial')} and its stability is the lowest. The current method keeps all 6 primitives fixed in size and shape at a small fit cost.</p></div>
{table(["e0_edward_original", "e0_b1_initial", "e0_b2_independent", "e0_b3_current"], "e0_b3_current", extra=[("Primitives", nprim), ("Max size change", drift), ("Minutes", mins)], cls={"e0_edward_original": "bug", "e0_b3_current": "ref"})}

<div class="prose"><h2>E1 · Do the primitives themselves change?</h2>
<p>No. Freeing scale and exponents lets them drift a lot without improving the fit, and tying them back with an L2 penalty moves the result towards the frozen version. The supervisor's question is answered: for this sequence a fixed set of primitive shapes is enough.</p></div>
{table(["e0_b3_current", "e1_intr_none", "e1_intr_soft1", "e1_intr_soft10", "e1_intr_soft100"], "e0_b3_current", extra=[("Max size change", drift)])}

<div class="prose"><h2>E2 · Which deformation parameters can be optimised reliably?</h2>
<p>These are hard constraints: each deformation parameter is either free on every frame, frozen at frame 0's value, restricted, or switched off entirely. Bending carries the fit, and turning it off or freezing it costs 11–16% Chamfer. Bending only along each primitive's long axis is a middle ground with the lowest jitter. Tapering can be frozen at no cost, which is the selected setting.</p></div>
{table(e2, "e0_b3_current", cls=win)}

<div class="prose"><h2>E3 · Soft regularisers, one at a time</h2>
<p>Each regulariser was added to the E2 winner at three weights. All are L2 (ridge-style) penalties towards a reference value except L1, which is a lasso-style penalty on the frame-to-frame change.</p>
<ul>
  <li><b>Pose anchor:</b> the stronger the anchor, the less jitter, with rotation jitter falling by over 95% at weight 10 for a small fit cost.</li>
  <li><b>Temporal smoothness:</b> at 0.1 it calms bending (lower acceleration) for free. Heavier weights cost fit.</li>
  <li><b>Tie to frame 0:</b> the best stability gain at 0.1.</li>
  <li><b>L1 sparse change:</b> freezes bending almost completely but costs 4–13% Chamfer at the weights tried. Smaller weights (0.01–0.05) are worth testing.</li>
</ul></div>
{table(e3, "e3_base", cls=win)}

<div class="prose"><h2>E4 · Combination, seeds and ablation</h2>
<p>The three winning regularisers combined, repeated with 3 seeds and compared with the current method over the same 3 seeds. The spread across seeds shows how much of a difference is real.</p></div>
{seed_table}
<div class="prose"><p>Note the seed spread. The current method's stability ranges from {min(g(n, 'label_stability_mean') for n in cur):.3f} to {max(g(n, 'label_stability_mean') for n in cur):.3f} across seeds, which is as large as most effects in E2 and E3. Rotation jitter is the one metric where the difference far exceeds the noise.</p>
<p>Leave-one-out: each row removes one regulariser from the combination. Only removing the pose anchor makes a difference. Without it, jitter returns to the level of the current method.</p></div>
{table(["e4_best_s0"] + loo, "e4_best_s0")}

<div class="prose">
  <h2>Caveats and next steps</h2>
  <ul>
    <li><b>One sequence.</b> Everything here is on bearVGG_Jump1. The next step is running the final setting and the current method on a handful of other DT4D animals and humanoids.</li>
    <li><b>Run-to-run noise.</b> Identical settings vary slightly between runs (compare the E3 base with the E2 winner). Differences smaller than the seed spread in E4 should not be over-read.</li>
    <li><b>Pick rule.</b> Winners were chosen automatically: consistency rank among runs within 5% of the reference's Chamfer. The threshold is a judgement call.</li>
    <li><b>Weights.</b> Only three weights per regulariser were tried. The L1 penalty in particular may work at lower weights.</li>
    <li><b>Not yet tested:</b> merging or splitting primitives over time, and whether a different reference frame gives a better initial decomposition.</li>
  </ul>
  <h3>Reproduce</h3>
  <p>Branch <code>evelyne-regularisation</code> on <code>Littled2/superflex</code>. The full grid is <code>bash experiments/run_all.sh &lt;bearVGG_Jump1.anime&gt; &lt;out&gt; 1,2,3,4,5,6,7 2</code>, and results are on <code>gxp-l4-0</code> in <code>~eo443/results/exp</code>.</p>
</div>
"""

if len(sys.argv) > 4 and sys.argv[4] == "viewer":
    TOP = f"""
<header>
  <div class="eyebrow">DeformingThings4D · bearVGG_Jump1 · 51 frames · {len(D)} runs</div>
  <h1>Bear primitive viewer</h1>
  <p class="lede">Every fitted run on the jumping bear, side by side. The coloured shapes are the primitives, and the grey ghost is the ground-truth bear. The same colour means the same primitive throughout a run.</p>
</header>"""
    BOTTOM = ""
    T = T.replace("<title>Bear Regularisation Report</title>", "<title>Bear Primitive Viewer</title>")
    T = T.replace("Click a table row below to load that run into pane B.", "Choose runs from the menus above each view.")
T = T.replace("<!--REPORT_TOP-->", TOP).replace("<!--REPORT_BOTTOM-->", BOTTOM)
T = T.replace("<script src=\"https://cdnjs", "<script>window.RUNINFO = " + json.dumps(RUNINFO) +
              "; window.DEFAULT_A = 'e0_b3_current'; window.DEFAULT_B = 'e4_best_s0';</script>\n<script src=\"https://cdnjs", 1)
open(OUT, "w", encoding="utf-8").write(T)
print("wrote", OUT, len(T) // 1024, "KB")
