# Research plan: next methods to test

**Research question.** Can a single-frame primitive model (SuperFlex, not retrained) produce a decomposition that stays consistent over an animation (the same primitives on the same body parts) while still fitting the ground-truth shape on every frame? The supervisor also asked whether primitives should merge or split over time.

**Where we are (29 Nov 2026).**
- On Edward's frame-by-frame pipeline (with the compiler bug fixed), **fixed size, roundness and taper, free bending, and a pose anchor** cut wobble by 87–96% at a 0–4% fit cost on bear, duck and drake.
- Nyana tested an average-shape reference (`avgref`) and wrote a joint all-frames fit. Both are now in `experiments/nyana/`.
- A duck comparison of all methods is running.

**Remaining weaknesses:**
1. Everything depends on the frame-0 decomposition.
2. Bending wobbles a little once pose is anchored.
3. The number and identity of primitives can never change.

Every experiment below is scored with `evaluate_run.py --seal 3` on **bear and duck** against Edward's method (bug fixed) and our best setting, using the fit, stability and jitter metrics.

---

## Stage A: decide the backbone (running now)
**Question:** does Nyana's joint fit or our frame-by-frame best setting give the better fit-versus-consistency trade-off?
- **Duck:** her 13 frame-by-frame runs, her joint fit, our current and best setting.
- **Then the bear:** her driver (`c_none`, `c_hard`, `c_hard_avgref`, `c_soft_w1_avgref`) and the joint fit.
- **Decision:** the backbone for later stages is whichever is better at equal consistency. If they're close, keep both.

## Stage B: quick wins (about half a day of compute and coding)
| # | idea | change | runs |
|---|---|---|---|
| B1 | **Joint fit + pose anchor** | copy of `temporal_optimization.py` with `--w-anchor`; anchor targets = its per-frame Kabsch poses (`Rinit`, `tinit`) | anchor 10 with smoothing at `w_acc` 10, and anchor 10 with no smoothing (`w_acc` 0); bear and duck |
| B2 | **Ours + average shape** | `run_dt4d.py --shape-ref <run>`: average scale, exponents and taper over an unconstrained run, then re-fit frame 0 | best setting + shape-ref; bear and duck |
| B3 | **Best reference frame** | score candidate frames by fitting the network every *k* frames (300 refinement steps each); choose the best by Chamfer plus part separation; then `run_dt4d.py --ref t --both-directions` (new: fit ref→end and ref→0, then merge) | chosen ref vs ref=0; bear and duck |

**Success:** better fit (Chamfer, F-score) at the same or better stability and jitter than our best setting.

## Stage C: motion-based part discovery (the main research contribution)
**Hypothesis:** the body's real parts are the groups of surface points that **move together rigidly** across the animation. Using them as the decomposition removes the dependence on one frame, and gives the merge/split behaviour a principled basis.

**Method (prototype):**
1. **Trajectories:** the 4,096 shared surface points on every frame (`SurfaceSamples.points`); correspondence is exact in DT4D.
2. **Rigidity affinity:**
   - build a k-nearest-neighbour graph on frame 0;
   - weight each edge by `exp(-var_t(|p_i(t) - p_j(t)|) / tau)`, since points on the same rigid part keep a constant distance.
3. **Clustering:** spectral clustering into K parts, with K set by the eigengap or matched to the network's primitive count. As a cross-check, try sequential RANSAC on per-frame Kabsch hypotheses.
4. **Look at the segmentation before fitting anything:** colour points by cluster in the viewer. This is cheap, CPU-only, and is a go/no-go check.
5. **Fit:** one primitive per cluster, initialised from the cluster's PCA box, then refined with SuperFlex's optimiser and the label loss using the cluster labels. Later frames run with our best setting (Procrustes + pose anchor). Variant: keep the network's primitives, but **merge** any that fall in one cluster and **split** any that span two.

**Tests:**
- segmentation quality, judged visually and by the number of parts;
- final fit, stability and jitter against ref-0 decompositions;
- the number of primitives used.

**Literature:**
- trajectory clustering into rigid parts on mesh sequences ([arXiv 1609.01371](https://arxiv.org/pdf/1609.01371));
- spectral segmentation of articulated mesh sequences ([arXiv 1405.6563](https://arxiv.org/pdf/1405.6563v1.pdf));
- RANSAC on rigid-motion hypotheses ([arXiv 2010.11735](https://arxiv.org/pdf/2010.11735.pdf), [arXiv 2603.02910](https://arxiv.org/html/2603.02910)).

No published method was found that produces temporally consistent **superquadric** decompositions; the nearest is D-Prism ([arXiv 2604.17082](https://arxiv.org/html/2604.17082v1)), which uses primitives plus a deformation network.

## Stage D: better motion priors (only if Stages B and C leave these problems)
| # | idea | change | metric it should improve |
|---|---|---|---|
| D1 | **Attachment constraint** | points near the boundary of two primitives on frame 0 (second-closest SDF within ε) must stay close to both; added to `compute_losses` like the label loss | a new "boundary gap" metric (limbs detaching) |
| D2 | **Bending anchor** | estimate each primitive's bend from the curvature of its own points along its long axis, and pull bending towards it | bend acceleration (wobble), Chamfer |
| D3 | **Light bending smoothing** | existing `--w-deform-temporal 0.1` on top of the winner | bend acceleration |

## Stage E: robustness and final evaluation (for the report)
- The top 2 methods with 3 seeds each (bear), plus duck and drake.
- Larger frame steps (stride 2 and 5): does the method survive bigger motion between fits?
- Optional: partial or occluded input (SuperFlex has occlusion configs).

## Merge/split (supervisor's question)
- **Edward's adaptive script recorded 0 split or merge events on the duck** (results in `~ejb246/superflex/results/duck_fly_adaptive`), and its source has since been removed, so it's effectively untested.
- Stage C is our route to this question: motion clusters decide when network primitives should merge or split. A follow-up would let clusters change over time windows (re-cluster per window, then match clusters between windows).

## Order and decision points
1. **Stage A** → choose the backbone.
2. **B1–B3** in parallel → adopt whatever helps.
3. **Stage C step 4 (visual check)** → if the clusters look like body parts, do the full Stage C.
4. **Stage D** only for problems that remain.
5. **Stage E** on the final 1–2 methods → write up.
