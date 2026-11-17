# Consistent SuperFlex primitives on DeformingThings4D

Fits **one** set of superquadrics to a whole DT4D animation. The reference frame X
is decomposed by the SuperFlex network and refined. Every other frame Y reuses X's
primitives: same slots, same count, and the same scale and exponents. Each frame
only re-fits pose, tapering and bending. The network itself is unchanged.

```
X:  network -> refine -> label each surface point with its primitive
Y:  start from previous frame -> move each primitive rigidly with its own points (Procrustes)
    -> pose-only stage -> pose + taper/bend stage (with label loss, intrinsics shared with X)
```

DT4D gives exact correspondence for free. Topology is fixed across frames, and
frame *t* = frame 0 vertices + `offsets[t]`. We sample 4096 surface points once on
X as (face, barycentric) pairs and place those same material points on every frame.

---

## 1. Requirements

* Linux with an NVIDIA GPU.
* A **CUDA toolkit with `nvcc`** whose version matches your PyTorch CUDA build.
  SuperFlex's PVCNN point encoder compiles its `.cu` kernels on first import
  (`superflex/functional/backend.py`, via `torch.utils.cpp_extension.load`), so the
  network can't run on CPU. Only the optimisation can run on CPU, and slowly.
* Python 3.10+, `gcc`/`g++`, `ninja`.

Check: `nvcc --version` and `python -c "import torch; print(torch.version.cuda)"`
should report the same major.minor version.

## 2. Install SuperFlex

```bash
git clone https://github.com/GabrielTavernini/superflex.git
cd superflex
python3 -m venv .venv && source .venv/bin/activate

# Install PyTorch first, built for your CUDA (example: CUDA 12.4).
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# torch-cluster BEFORE requirements.txt: install PyG's prebuilt wheel. Otherwise pip
# tries to build it from source in an isolated env and fails with "No module named 'torch'".
TORCH=$(python -c "import torch;print(torch.__version__.split('+')[0])")
CUDA=$(python -c "import torch;print('cu'+torch.version.cuda.replace('.',''))")
pip install torch-cluster -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html

pip install -r requirements.txt
pip install -e .
```

If `torch-cluster` still tries to build from source (no wheel for your versions),
build it against the installed torch: `pip install --no-build-isolation torch-cluster`.

You can skip `python setup_sampler.py build_ext --inplace`; it's only needed for training.

### 2b. Alternative: install with conda

With conda, the CUDA toolkit (`nvcc`) goes inside the environment, so you don't need a
system-wide install. PyTorch itself is installed with pip, because PyTorch no longer
publishes conda packages.

```bash
nvidia-smi    # the "CUDA Version" shown is the highest your driver supports; pick a toolkit <= it

git clone https://github.com/GabrielTavernini/superflex.git
cd superflex

conda create -n superflex python=3.11 -y
conda activate superflex

# CUDA toolkit with nvcc + headers, pinned to the same version as the torch build below
conda install -c "nvidia/label/cuda-12.4.0" cuda-toolkit -y
conda install -c conda-forge ninja -y

# Point PyTorch's extension builder at the env's CUDA (persisted in the env)
conda env config vars set CUDA_HOME=$CONDA_PREFIX
conda deactivate && conda activate superflex

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# torch-cluster must come BEFORE requirements.txt (prebuilt wheel, see section 2)
TORCH=$(python -c "import torch;print(torch.__version__.split('+')[0])")
pip install torch-cluster -f https://data.pyg.org/whl/torch-${TORCH}+cu124.html
pip install -r requirements.txt
pip install -e .

# check: the versions should match, and nvcc should be the conda one
nvcc --version && which nvcc
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

To use a different CUDA version, change all three places together: the
`cuda-toolkit` label, the `cuXXX` torch index URL, and the `torch-cluster` wheel URL.

**If the kernel build fails with an "unsupported GNU version" error:** your system
`gcc` is newer than this CUDA version supports. Install a compiler into the env and
point the build at it:

```bash
conda install -c conda-forge gxx=12 -y
conda env config vars set CC=$CONDA_PREFIX/bin/gcc CXX=$CONDA_PREFIX/bin/g++
conda deactivate && conda activate superflex
rm -rf ~/.cache/torch_extensions    # clear the failed build
```

## 3. Download the checkpoint

You only need the `superflex` checkpoint (ShapeNet, with tapering and bending):

```bash
gdown --folder 1Ospu8mFz4kEQf5a6pnOOx87z-xWR6kQe -O checkpoints/superflex
# or everything: bash scripts/download_checkpoints.sh
```

`checkpoints/superflex/` should contain `ckpt.pt` and `config.yaml`.

**Sanity check:** `python demo_optimization.py` should compile the CUDA kernels
(slow the first time), fit `examples/chair.glb`, and serve a viewer on
http://localhost:8080. If this works, the add-on will too.

## 4. Get DeformingThings4D

Request access through the Google form linked in the
[DT4D README](https://github.com/rabbityl/DeformingThings4D). You'll be emailed a
download link. Each sequence is `<object>_<action>/<object>_<action>.anime` under
`animals/` or `humanoids/`, for example:

```
data/DT4D/animals/bear3EP_Agression/bear3EP_Agression.anime
```

## 5. Install this add-on

Copy `sfdt4d/` and `run_dt4d.py` into the SuperFlex repo root, next to `demo_optimization.py`:

```
superflex/
├── run_dt4d.py
├── sfdt4d/
│   ├── dt4d.py          # .anime reader, shared surface samples, occupancy points
│   └── consistent.py    # optimiser subclass, label loss, Procrustes transfer
├── superflex/ ...
└── checkpoints/superflex/
```

Run everything from the repo root with the venv active.

## 6. Check the up axis (once per dataset)

SuperFlex was trained y-up. Fit only the reference frame and look at the result:

```bash
python run_dt4d.py --anime data/DT4D/animals/bear3EP_Agression/bear3EP_Agression.anime \
    --target 0 --out results/check_up
```

Open `results/check_up/frame_0000_mesh.ply` and `frame_0000_sq.ply` in MeshLab or
Blender. If the animal is lying on its side, or the primitives are poor, rerun with `--up z`.

## 7. Run a sequence

```bash
python run_dt4d.py \
    --anime data/DT4D/animals/bear3EP_Agression/bear3EP_Agression.anime \
    --out results/bear_agression \
    --stride 2            # fit every 2nd frame, each starting from the previous fit
```

The output folder contains:

| file | contents |
|---|---|
| `frame_XXXX.npz` | primitives in world units (`PredictionHandler` format, load with `PredictionHandler.from_npz`) |
| `frame_XXXX_sq.ply` | superquadric mesh, one colour per slot, **same colour = same primitive on every frame** |
| `frame_XXXX_mesh.ply` | input mesh for that frame |
| `labels.npy` | which primitive owns each of the 4096 shared surface points |
| `report.json` | per frame: IoU after transfer and after fitting, label loss, scale/exponent drift from X |

Import the `_sq.ply` files as a sequence in Blender to scrub through the animation.

To decompose just two shapes X and Y, give the frames explicitly:
`--ref 0 --frames 40`. To still step through the in-between frames, use
`--ref 0 --target 40 --stride 5`; only the final fit is the one you want, but the
intermediate fits are saved too.

To process the whole dataset:

```bash
for f in data/DT4D/*/*/*.anime; do
  n=$(basename "$f" .anime)
  python run_dt4d.py --anime "$f" --out "results/$n" --stride 2
done
```

## 8. Options

| flag | default | meaning |
|---|---|---|
| `--ref` | 0 | reference frame X; it decides how many primitives there are and what each one is |
| `--target`, `--stride` | last, 1 | fit `ref+stride, ref+2·stride, …, target`, chained |
| `--frames` | – | explicit comma list, fitted in order, chained |
| `--intrinsics` | `hard` | `hard`: X's scale and exponents frozen. `soft`: L2-tied with `--w-intr`. `none`: free |
| `--w-label` | 1.0 | weight on "point *i* lies on its own primitive" |
| `--iters-x / --iters-pose / --iters-full` | 1000 / 200 / 500 | iterations for X, the pose-only stage, and the full stage |
| `--pose-lr-mult` | 5 | the stock pose learning rate (2e-3) is low for large motions |
| `--transfer none` | – | ablation: plain warm start with no Procrustes (what you tried originally) |
| `--init-npz` | – | start X from a saved prediction instead of running the network |
| `--up` | `y` | `z` if the data is z-up |

## 9. What changed relative to stock SuperFlex

Nothing in the model. The subclass `ConsistentSQOptimization` (in `sfdt4d/consistent.py`) changes the optimisation stage:

1. **Fixed normalisation.** The stock `normalize()` re-centres and rescales each
   shape by its own extent, so a "scale" means something different on each frame.
   Here every frame uses X's centre and scale.
2. **Exist mask from X, pruning and reorient off.** Both of those make per-shape
   decisions that would break slot correspondence.
3. **Label loss.** The untruncated |SDF| of each surface point to the primitive that
   owns it on X. Unlike the truncated SDF and sharp IoU losses, it still pulls when a
   primitive is far away, and it stops primitives from swapping parts.
4. **Shared intrinsics.** `raw_scale` and `raw_exponents` are copied exactly from X
   and frozen (`hard`), or tied to X (`soft`).
5. **Staged optimisation.** Pose first at a higher learning rate, then pose plus
   tapering and bending (plus intrinsics if not `hard`). The best iterate is kept.
6. **Bending export fix.** The stock `SuperQOptimization.update_handler()` writes
   bending curvature `kb` in normalised units, without dividing by the normalisation
   scale. ShapeNet is already roughly unit-scaled so it doesn't show there, but on DT4D
   (arbitrary units) the exported curvature can be tens of times too large, and every
   chained frame would start from it. The subclass fixes this; it's tested in
   `tests/` (50× units: stock gives kb 0.883, correct value 0.016).

## 10. Limitations and tips

* **X fixes the decomposition for the whole sequence.** If two parts touch in X (legs
  together, arm against the body), the network may give them one primitive, and that
  stays true on every frame. Pick a reference frame where the parts are separated
  (`--ref`), such as a rest or T-pose.
* **The network was trained on ShapeNet (furniture and similar), not animals.** The
  initial prediction on X can be rough. The X refinement (`--iters-x`) matters more
  than usual, so raise it if X's IoU in `report.json` is low.
* **Fast motion:** use a smaller `--stride`. Each step only needs to be small enough
  that Procrustes plus the label loss can recover it.
* **Occupancy** uses voxelise-and-fill (same as `demo_optimization.py`), which is
  approximate for non-watertight DT4D meshes. If IoU looks wrong but the primitives
  look right, this is the likely cause.
* `torch.compile` recompiles when the trainable parameter set changes between
  stages, so the first frame is slower.

## 11. Smoke test without a GPU or DT4D

```bash
python tests/make_synthetic.py tests/arm.anime tests/init.npz   # two boxes, second swings 90°
TORCHDYNAMO_DISABLE=1 python run_dt4d.py --anime tests/arm.anime --init-npz tests/init.npz \
    --out tests/out --stride 3 --device cpu --iters-x 150 --iters-pose 60 --iters-full 120
```

Expected: 2 primitives, IoU about 0.95 on X and about 0.89–0.93 on frames 3, 6 and 9,
with `scale drift 0.00e+00`.
