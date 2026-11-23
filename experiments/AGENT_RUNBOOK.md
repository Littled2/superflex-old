# Agent runbook: run the SuperFlex regularisation grid in Colab

These are instructions for a browser agent such as Claude in Chrome. The agent drives one Colab notebook that is already open and authorised, and runs a fixed experiment grid. Every choice is made by a script (`experiments/pick_best.py`), so the agent never has to judge results.

---

## Part A: for the human, before handing over

The agent must not handle sign-ins, tokens or permission dialogs, so do these yourself:

1. **Branch.** Push `evelyne-regularisation` to GitHub (`Littled2/superflex`). It must include `experiments/pick_best.py`.
2. **Data.** Upload `bearVGG_Jump1.anime` to Drive at `MyDrive/superflex_exp/data/bearVGG_Jump1/bearVGG_Jump1.anime`.
3. **Chrome.** Sign in to the Google account that has Colab Pro.
4. **Notebook.** In Colab: File → Open notebook → GitHub (tick private repos) → `Littled2/superflex`, branch `evelyne-regularisation` → `experiments/colab_setup.ipynb`.
5. **GPU.** Runtime → Change runtime type → GPU.
6. **Token.** Secrets (key icon) → add `GITHUB_TOKEN` (a read-only token for the repo) → turn on notebook access.
7. **Drive.** Run the first two code cells (GPU check, Drive mount) and approve the Drive permission pop-up.
8. **Budget.** Fill in `BUDGET_HOURS` below, then give the agent this file with the Colab tab open.

**BUDGET_HOURS = ____** (the most GPU hours the agent may use; it stops when the estimate goes over)

---

## Part B: instructions for the agent

### Your job
Run experiment groups E0 to E5 in the open Colab notebook, in order, using the commands below. Then report the results. You are done when step 7 is complete, or when a stop condition below is met.

### Rules
- Work only in the Colab tab you were given. Add new code cells to this notebook when a step says so.
- **Never:**
  - type passwords or tokens, or sign in to anything;
  - approve permission or OAuth pop-ups;
  - buy or upgrade compute;
  - change sharing settings;
  - delete files on Drive;
  - edit code by hand.
  `pick_best.py` is the only thing that edits `experiments/grid.yaml`.
- If a sign-in, permission or payment dialog appears, **stop and tell the human.**
- To run a cell, click into it and press **Ctrl+Enter** (or its ▶ button). A cell is finished when its spinner stops and the run indicator turns into a number or a check mark.
- Long cells run for hours. Check every 10–15 minutes by reading the cell's output. Don't re-run a cell while it's still running.
- If Colab shows "Are you still there?" or a similar idle prompt, dismiss it. This is the only dialog you may click through.

### Stop conditions: stop and report to the human
- A sign-in, permission or payment dialog.
- The setup cells fail twice in a row.
- `e0_b3_current` has **IoU mean below 0.75**. That means something is wrong with the environment.
- The time estimate in step 2 is over `BUDGET_HOURS`.
- `pick_best.py` exits with an error, for example a missing reference run.
- Colab says you're out of compute units, or that no GPU is available.

### If the runtime disconnects
1. Click **Reconnect**.
2. Re-run every cell from the top down to the one that prints `model ok`. That's the setup.
3. **If the VM was reset** (the clone cell prints clone output instead of finishing silently), `grid.yaml` edits are lost. Re-run the `pick_best.py` cells you've already done (steps 4 and 5) before continuing. They're deterministic and read the finished results from Drive.
4. Re-run the group cell that was interrupted. Finished runs are skipped automatically.

---

### Step 1: setup
Run every cell from the top down to the one that prints `model ok`. If the human already ran the first two, skip them.

Check:
- The GPU cell prints a GPU name and `True`.
- The last setup cell prints `model ok`.

### Step 2: E0 (baselines) and budget check
1. Run the cell under "2. E0: baselines" (`run_grid.py ... --groups E0`). Wait until it finishes; this can take over an hour.
2. Run the summary cell after it, which prints a markdown table.
3. In the table, find the row `e0_b3_current`:
   - If **IoU mean < 0.75**, stop and report.
   - Read its **minutes** value. Estimate the rest of the grid as minutes × 34 / 60 hours, and report this number. If it's above `BUDGET_HOURS`, stop.

### Step 3: E1 and E2
In the last cell, change the first line to `GROUPS = 'E1 E2'` and run the cell. It takes many hours; check every 10–15 minutes.

When it finishes, look for `failed runs:` at the end of the output. If there is a failed run, run the cell once more (finished runs are skipped). If it still fails, record its name and continue.

### Step 4: pick the E2 winner
Add a new code cell, paste this in and run it:
```
!python experiments/pick_best.py e2 --root "{OUT_ROOT}" --write
!grep -n "best_e2:" experiments/grid.yaml
```
Record the printed `best_e2 = [...]` line, and which run it came from.

### Step 5: E3, then pick the E3 winners
1. In the last cell, set `GROUPS = 'E3'` and run it. Wait for it to finish.
2. Add a new code cell and run:
```
!python experiments/pick_best.py e3 --root "{OUT_ROOT}" --write
!grep -n -E "best_e3:|^  - \{name: e4_minus" experiments/grid.yaml
```
3. Record the `best_e3 = [...]` line and any `added leave-one-out run ...` lines.

### Step 6: E4 and E5
In the last cell, set `GROUPS = 'E4 E5'` and run it. Wait for it to finish, with the same retry-once rule as step 3.

### Step 7: final summary and report
Add a new code cell and run:
```
!cp experiments/grid.yaml "{OUT_ROOT}/grid_used.yaml"
!python experiments/summarise.py --root "{OUT_ROOT}"
!nvidia-smi --query-gpu=name --format=csv,noheader
```

Then report back to the human with:
1. The GPU name, and the minutes per run for `e0_b3_current`.
2. The `best_e2` and `best_e3` lines, and which runs they came from.
3. The full markdown table from the last command, copied as it is.
4. The names of any runs that failed twice, with the last 20 lines of their log. Get these by running `!tail -20 "{OUT_ROOT}/<run name>/log.txt"` in a new cell.
5. Where the results are: `MyDrive/superflex_exp/results/exp/`, which holds `summary.md`, `summary.csv`, `plots/` and `grid_used.yaml`.

Don't interpret the results or draw conclusions. Just report the items above.
