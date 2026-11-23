# Runbook: regularisation experiments on bearVGG_Jump1

You'll run the experiment grid on a Colab GPU and send the results back. You don't need to change any code. The only file you edit is `experiments/grid.yaml`, and only at two marked points.

**Time needed:** about 30 minutes of hands-on work, spread over a few sessions, plus GPU time. How much GPU time depends on how long one run takes; step 4 tells you how to measure it.

---

## What this is

We fit one set of superquadric primitives to a whole DT4D animation. The reference frame X is decomposed by SuperFlex, and every later frame re-fits the same primitives. The supervisor asked us to:

1. measure which per-frame parameters can be optimised reliably, constrain those that can't, and regularise the rest;
2. check whether the primitives themselves need to change over time;
3. evaluate later frames against the ground-truth geometry, alongside two baselines.

The grid (`experiments/grid.yaml`) has six groups:

| group | question | runs |
|---|---|---|
| E0 | Baselines: our first run, the network on every frame independently, and the current method | 3 |
| E1 | Do the primitives' scale and shape need to change over time? | 4 |
| E2 | Which deformation parameters (taper, bend) should be constrained? | 11 |
| E3 | Does each soft regulariser help on its own? | 10 |
| E4 | Best combination, repeated with 3 seeds | 5 + ablations |
| E5 | Does the best setup survive larger steps between frames? | 4 |

---

## 1. Before you start

- [ ] **Branch pushed.** Check that `evelyne-regularisation` exists on GitHub (`Littled2/superflex`). If it doesn't, ask Evelyne.
- [ ] **Google account with Colab Pro**, or another GPU notebook service. These steps assume Colab.
- [ ] **The bear data.** You need `bearVGG_Jump1.anime` from DeformingThings4D. Whoever ran `results/bearVGG_Jump1` has it. Otherwise, request access via the [DT4D form](https://github.com/rabbityl/DeformingThings4D).
- [ ] **GitHub token.** The repo is private.
  1. Go to GitHub → Settings → Developer settings → Fine-grained tokens.
  2. Create a token with **read-only Contents** access to `Littled2/superflex`.
  3. Copy it.

## 2. Put the data on Google Drive

Upload the `.anime` file to exactly this path:

```
MyDrive/superflex_exp/data/bearVGG_Jump1/bearVGG_Jump1.anime
```

Results are also written under `MyDrive/superflex_exp/`, so nothing is lost if Colab disconnects.

## 3. Open the notebook

1. In Colab: File → Open notebook → **GitHub** tab. Tick "Include private repos", pick `Littled2/superflex` and branch `evelyne-regularisation`, and open `experiments/colab_setup.ipynb`. You can also download the file from GitHub and use File → Upload notebook.
2. Runtime → Change runtime type → **GPU** (T4 is fine; L4/A100 is faster).
3. Click the **key icon** (Secrets) on the left. Add a secret named `GITHUB_TOKEN`, paste the token, and switch on "Notebook access".

## 4. Run E0 and check the environment

Run the cells from the top down to the E0 summary.

- **The first time in a session takes about 10 minutes.** That covers installing, downloading the checkpoint, and compiling the CUDA kernels. The "model ok" cell compiles them.
- E0 then runs three full sequences (51 frames each).

**Check before going further:**

- [ ] **Environment.** The `e0_b3_current` row should have IoU around 0.85 (the frame-0 IoU should be about 0.88). This matches the earlier run. If it's far off (say below 0.75), stop and tell Evelyne.
- [ ] **Time per run.** Note the **minutes** column for `e0_b3_current`. Multiply by about 35 for the full grid, and check it fits your compute units.
- [ ] **Failed runs.** If a run failed, `run_grid.py` prints `FAILED` and the path to its `log.txt`.

## 5. Run E1 and E2

In the last notebook cell, set `GROUPS = 'E1 E2'` and run it. If Colab disconnects, reconnect, re-run the setup cells (everything down to "model ok"), then re-run this cell. Finished runs are skipped.

### Pick the best E2 setup

Open `MyDrive/superflex_exp/results/exp/summary.md`. Compare the `e2_*` rows with `e0_b3_current`, the current method.

Choose the run that **improves consistency** without making **CD mean** (fit to the ground truth; lower is better) worse by more than 5%. The "CD vs ref" column shows that percentage. If several qualify, prefer the one with fewer free parameters, e.g. `freeze-x` or `off` over `full`.

| column | means | better |
|---|---|---|
| `stability` | share of surface points still owned by their original primitive | higher |
| `jitter t` | how far primitives move away from their own points' motion, per frame | lower |
| `jitter rot°` | the same for rotation, in degrees | lower |

Then edit `experiments/grid.yaml` (in Colab's file browser under `/content/superflex/experiments/`). Copy the chosen run's flags into `best_e2`. For example, if `e2_ton_bsingle` wins:

```yaml
  best_e2: ["--taper", "on", "--bend", "single"]
```

If none of them beats `e0_b3_current`, leave `best_e2` as it is.

## 6. Run E3

Set `GROUPS = 'E3'` and run it. In `summary.md`, compare each `e3_*` row against `e3_base`, using the same rule as in step 5. Each regulariser was tried at weights 0.1, 1 and 10.

Set `best_e3` to `best_e2`'s flags **plus** the winning weight for each regulariser that helped. For example:

```yaml
  best_e3: ["--taper", "on", "--bend", "single", "--w-pose-anchor", "1", "--w-deform-temporal", "0.1"]
```

Then add one leave-one-out run to E4 for each regulariser you included, with its weight set to 0:

```yaml
  - {name: e4_minus_pose,  group: E4, base: best_e3, flags: ["--w-pose-anchor", "0"]}
  - {name: e4_minus_dtemp, group: E4, base: best_e3, flags: ["--w-deform-temporal", "0"]}
```

## 7. Run E4 and E5

Set `GROUPS = 'E4 E5'` and run it.

## 8. Send the results back

Download the whole `MyDrive/superflex_exp/results/exp/` folder. If space is tight, send at least `summary.md`, `summary.csv`, `plots/`, and every run's `metrics.json` and `report.json`. Note in a message:

- which GPU you used and the minutes per run;
- what you set `best_e2` and `best_e3` to, and why;
- any failed runs, with their `log.txt`.

---

## Troubleshooting

| problem | fix |
|---|---|
| `assert os.path.exists(ANIME)` fails | The `.anime` file isn't at the path in step 2. Fix the path, or change `ANIME` in cell 2. |
| Clone asks for a password, or fails with 403/404 | The `GITHUB_TOKEN` secret is missing, the notebook can't access it, or the token has no access to the repo. |
| `torch-cluster` build errors | Colab's torch version has no prebuilt wheel. Run `!pip install --no-build-isolation torch-cluster`, then re-run the install cell. |
| CUDA kernel compile fails ("unsupported GNU version") | Restart the runtime and re-run from the top. If it persists, tell Evelyne. |
| A run dies with CUDA out-of-memory | Switch to a bigger GPU, or re-run that group. Finished runs are kept. |
| Colab disconnected mid-group | Reconnect, re-run the setup cells (down to "model ok"), then the group cell. Finished runs are skipped, and the run that was interrupted restarts from scratch. |
| You want to redo a run | Delete its folder in `MyDrive/superflex_exp/results/exp/`, or add `--force` to the `run_grid.py` command. |

## Reference

- What every flag and metric means: `experiments/README.md`
- Score any old results folder: `python evaluate_run.py --run <folder> --anime <file.anime>`
- Check the code on CPU without a GPU or data, in about 45 minutes: `TORCHDYNAMO_DISABLE=1 python superflex_dt4d/tests/check_regularisation.py /tmp/checks`
