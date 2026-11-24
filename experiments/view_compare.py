"""Side-by-side viser viewer for several run_dt4d.py result folders, with one frame slider.

Based on Edward's view_dt4d.py (one folder); this places each folder next to the
previous one along x so runs on the same sequence can be compared frame by frame.

  python experiments/view_compare.py ~/results/seq_duck_fly/current ~/results/seq_duck_fly/best_pose10 \
      --names "current method" "pose anchor" --port 8093          # on the server
  ssh -L 8093:localhost:8093 you@server                            # on your laptop, then open http://localhost:8093

Same colour = same primitive slot on every frame of a run.
"""
import argparse
import glob
import os
import re
import time

import numpy as np
import trimesh
import viser

p = argparse.ArgumentParser()
p.add_argument("folders", nargs="+")
p.add_argument("--names", nargs="*", default=None, help="one label per folder")
p.add_argument("--port", type=int, default=8080)
p.add_argument("--gap", type=float, default=0.3, help="space between runs, as a fraction of the shape width")
a = p.parse_args()
names = a.names or [os.path.basename(os.path.normpath(f)) for f in a.folders]
assert len(names) == len(a.folders), "give one --names entry per folder"


def frames_in(folder):
    return sorted(int(re.search(r"frame_(\d+)_sq\.ply", f).group(1))
                  for f in glob.glob(os.path.join(folder, "frame_*_sq.ply")))


frames = sorted(set.intersection(*(set(frames_in(f)) for f in a.folders)))
if not frames:
    raise SystemExit("no frame shared by all folders (need frame_XXXX_sq.ply in each)")
print(f"{len(frames)} frames shared by {len(a.folders)} runs")

# spacing from the first run's input mesh over all frames
ext = np.array([trimesh.load(os.path.join(a.folders[0], f"frame_{t:04d}_mesh.ply"), process=False).bounds
                for t in frames])
width = float(ext[:, 1, 0].max() - ext[:, 0, 0].min())
step = width * (1 + a.gap)

server = viser.ViserServer(port=a.port)
server.scene.set_up_direction([0.0, 1.0, 0.0])

handles = {t: [] for t in frames}
for k, (folder, name) in enumerate(zip(a.folders, names)):
    dx = k * step
    root = f"/run{k}"
    server.scene.add_frame(root, position=(dx, 0.0, 0.0), show_axes=False)
    server.scene.add_label(f"{root}/label", text=name, position=(0.0, float(ext[:, 1, 1].max()) * 1.15, 0.0))
    for t in frames:
        stem = os.path.join(folder, f"frame_{t:04d}")
        sq = server.scene.add_mesh_trimesh(f"{root}/f{t}/primitives", trimesh.load(stem + "_sq.ply", process=False))
        m = trimesh.load(stem + "_mesh.ply", process=False)
        mesh = server.scene.add_mesh_simple(f"{root}/f{t}/input", m.vertices, m.faces,
                                            color=(200, 200, 200), opacity=0.35)
        handles[t].append((sq, mesh))
    print(f"loaded {name}")

slider = server.gui.add_slider("frame", min=0, max=len(frames) - 1, step=1, initial_value=0)
label = server.gui.add_text("frame id", initial_value=str(frames[0]), disabled=True)
show_sq = server.gui.add_checkbox("primitives", initial_value=True)
show_mesh = server.gui.add_checkbox("input mesh", initial_value=True)
play = server.gui.add_checkbox("play", initial_value=False)
speed = server.gui.add_slider("frames per second", min=1, max=15, step=1, initial_value=4)


def refresh(_=None):
    cur = frames[int(slider.value)]
    label.value = str(cur)
    for t, hs in handles.items():
        for sq, mesh in hs:
            sq.visible = (t == cur) and show_sq.value
            mesh.visible = (t == cur) and show_mesh.value


for g in (slider, show_sq, show_mesh):
    g.on_update(refresh)
refresh()


@server.on_client_connect
def _(client: viser.ClientHandle) -> None:
    centre = np.array([(len(a.folders) - 1) * step / 2, float(ext[:, :, 1].mean()), float(ext[:, :, 2].mean())])
    client.camera.look_at = tuple(centre)
    client.camera.position = tuple(centre + np.array([0.0, width * 0.4, width * (1.2 + 0.8 * len(a.folders))]))


print(f"viewer on http://localhost:{a.port}")
while True:
    if play.value:
        slider.value = (int(slider.value) + 1) % len(frames)
        time.sleep(1.0 / speed.value)
    else:
        time.sleep(0.1)
