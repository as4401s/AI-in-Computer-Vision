"""view.py : look at a trained scene in the browser. You can turn it with the mouse.

What it needs:   numpy, torch, viser, and a trained scene in data/out/NAME/blobs (made by train.py)
What to expect:  a line with an address on your own computer. Open it in a browser. Stop with Ctrl and C.

  python view.py office
  python view.py office fixed
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import viser

from small_raster import turn_matrices

name, option = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
folder = Path(__file__).resolve().parents[1] / "data" / "out" / name / ("blobs" + option)
blobs = np.load(sorted(folder.glob("0*.npz"))[-1])                       # the last saved step
views = np.load(folder / "cameras.npz")["views"]                         # the cameras of the photos

# viser wants the covariance of every blob: turn x sizes squared x turn back
turn = turn_matrices(torch.tensor(blobs["quats"])).numpy()
sizes = np.exp(blobs["scales"])
covariances = turn * sizes[:, None] ** 2 @ turn.transpose(0, 2, 1)

server = viser.ViserServer()
server.scene.set_up_direction(-views[:, 1, :3].mean(0))      # we held the camera upright
server.scene.add_gaussian_splats(
    "/scene", centers=blobs["means"], covariances=covariances, rgbs=blobs["colors"].clip(0, 1),
    opacities=1 / (1 + np.exp(-blobs["opacities"]))[:, None])

view = views[0]                                                          # start at the place of the first photo


@server.on_client_connect
def start_here(client):
    client.camera.position = -view[:3, :3].T @ view[:3, 3]
    client.camera.look_at = client.camera.position + view[2, :3]


while True:
    time.sleep(1)
