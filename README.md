# Consistent SuperFlex primitives on DeformingThings4D

Fits **one** set of superquadrics to a whole DT4D animation, so the same primitives sit on the
same body parts in every frame while still fitting each frame. The SuperFlex network is not
retrained: it decomposes frame 0 once, and every later frame reuses those primitives.

```
pass 1:  frame 0: network -> refine -> label each tracked surface point with its primitive
         frame t: start from frame t-1 -> move each primitive rigidly with its own points (Procrustes)
                  -> pose-only steps -> steps on everything (size, roundness and taper free)
average: each primitive's size, roundness and taper over all frames of pass 1
pass 2:  the same, starting from pass 1's frame 0 with the averaged shape, which then stays fixed;
         bending is free and a pose anchor keeps each primitive near where its own points moved
```

DT4D gives exact correspondence for free. Topology is fixed across frames, and
frame *t* = frame 0 vertices + `offsets[t]`. We sample 4096 surface points once on frame 0
as (face, barycentric) pairs and place those same points of the body on every frame.

The full experiment code (every option tested, including rejected ones, Nyana's scripts and
the viewers) is on the `evelyne-regularisation` branch.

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

## 5. Files

```
superflex/                      (repo root)
├── run_me.py                   # the method: settings at the top, then pass 1, average, pass 2, scoring
├── sfdt4d/
│   ├── dt4d.py                 # .anime reader, tracked surface points, inside/outside points
│   ├── consistent.py           # optimiser subclass (label loss, fixed shape, pose anchor), Procrustes transfer
│   └── metrics.py              # Chamfer, F-score, IoU, label stability, rotation jitter
├── superflex/ ...              # SuperFlex itself, unchanged
└── checkpoints/superflex/
```

Run everything from the repo root with the environment active.

## 6. Run an animation

Set the animation and output folder at the top of `run_me.py`:

```python
ANIMATION_PATH = "data/DT4D/animals/duck_fly/duck_fly.anime"
OUT_FOLDER = "results/duck_fly"
```

then

```bash
python run_me.py
```

The output folder contains:

| file | contents |
|---|---|
| `frame_XXXX.npz` | primitives in world units (load with `PredictionHandler.from_npz`) |
| `labels.npy` | which primitive owns each of the 4096 tracked surface points |
| `samples.npz`, `run_meta.json` | the tracked points and settings, so the run can be scored again |
| `report.json` | the fitting losses per frame |
| `metrics.json` | the scores (with `EVALUATE = True`) |
| `shape_free/` | pass 1, which the averaged shape comes from |

## 7. Settings (top of `run_me.py`)

| setting | value | meaning |
|---|---|---|
| `AVERAGE_SHAPE` | `True` | Nyana's average shape (pass 1 + average); `False` fixes the shape to frame 0's own fit |
| `POSE_ANCHOR_WEIGHT` | 10 | strength of the pull towards each primitive's Procrustes-moved pose |
| `STEPS_FRAME_0 / STEPS_POSE_ONLY / STEPS_ALL` | 1000 / 200 / 500 | refinement steps on frame 0, then per later frame |
| `POSE_LEARNING_RATE_BOOST` | 5 | the stock pose learning rate (2e-3) is low for large motions |
| `SEAL_VOXELS` | 3 | gap closing before the mesh is filled, for the inside/outside points (Nyana's fix) |
| `EVALUATE` | `True` | score the result against the ground truth when done |

## 8. What changed relative to stock SuperFlex

Nothing in the model. `ConsistentSQOptimization` (in `sfdt4d/consistent.py`) changes the optimisation stage:

1. **Fixed normalisation.** The stock `normalize()` re-centres and rescales each
   shape by its own extent, so a "scale" means something different on each frame.
   Here every frame uses frame 0's centre and scale.
2. **Pruning and reorient off.** Both make per-frame decisions that would break the
   correspondence between frames.
3. **Label loss.** The untruncated distance of each tracked point to the primitive that
   owns it on frame 0. It still pulls when a primitive is far away, and stops primitives
   from swapping parts.
4. **Fixed shape.** Size, roundness and taper are held fixed (to the average over pass 1);
   only pose and bending are fitted.
5. **Pose anchor.** A squared penalty on each primitive's position and rotation moving away
   from where the rigid motion of its own points put it.
6. **Staged optimisation.** Pose first at a higher learning rate, then everything that is
   not fixed. The best step is kept. All parameters stay trainable as far as torch.compile
   is concerned (switching them on and off between stages stops some from ever updating).
7. **Bending export fix.** The stock `update_handler()` writes bending curvature in
   normalised units. On DT4D (arbitrary units) the exported curvature can be tens of times
   too large, and every chained frame would start from it. The subclass fixes this.
8. **Inside/outside points.** The mesh is sealed (gaps closed by 3 voxels) before it is
   filled, because many DT4D meshes are made of open pieces.

## 9. Limitations and tips

* **Frame 0 fixes the decomposition for the whole animation.** If two parts touch in
  frame 0, the network may give them one primitive, and that stays true on every frame.
* **The network was trained on ShapeNet (furniture and similar), not animals.** The
  initial prediction can be rough, so the frame 0 refinement matters.
* `torch.compile` compiles on the first steps, so the first frame is slower.
