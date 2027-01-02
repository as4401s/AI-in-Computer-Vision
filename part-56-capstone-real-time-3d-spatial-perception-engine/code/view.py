"""view.py : a window for the night shift. The map in your browser: turn it with the mouse, type a word, or ask the agent.

What it needs:   numpy, torch, viser, and FOLDER/blobs.npz, names.npz, things.json, map.npz. For questions also transformers (see answer.py)
What to expect:  a line with an address on your own computer. Open it in a browser. Stop with Ctrl and C.

  python view.py ../data/table1
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import viser

from answer import Map, answer
from small_raster import turn_matrices

folder = Path(sys.argv[1])
world, blobs, place = Map(folder), np.load(folder / "blobs.npz"), np.load(folder / "map.npz")
names = np.load(folder / "names.npz")["name"] if (folder / "names.npz").exists() else np.full(len(blobs["means"]), -1)

# the blobs live in the numbers of the network. We move them into the metres of the table
scale, turn, shift = float(place["scale"]), place["turn"], place["shift"]
centres = scale * blobs["means"].astype(float) @ turn.T + shift
own = turn @ turn_matrices(torch.tensor(blobs["quats"].astype(np.float32))).numpy()
sizes = scale * np.exp(blobs["scales"].astype(float))
covariances = own * sizes[:, None] ** 2 @ own.transpose(0, 2, 1)
solid = 1 / (1 + np.exp(-blobs["opacities"].astype(float)))[:, None]

server = viser.ViserServer()
server.scene.set_up_direction((0., 0., 1.))
window = server.scene.add_gaussian_splats("/table", centers=centres, covariances=covariances, rgbs=blobs["colors"].clip(0, 1).astype(np.float32), opacities=solid)
shown = []


def light_up(things, line=None):
    """Draws a yellow box around every thing in the list, and a line between two points."""
    while shown:
        shown.pop().remove()
    for t in things:
        low, high = np.array(t["low"]), np.array(t["high"])
        shown.append(server.scene.add_box("/box/" + t["name"], color=(255, 211, 77), dimensions=high - low, position=(low + high) / 2, wireframe=True))
        shown.append(server.scene.add_label("/name/" + t["name"], t["name"], position=(*((low + high) / 2)[:2], high[2] + .04)))
    if line is not None:
        shown.append(server.scene.add_line_segments("/line", points=np.array([line]), colors=np.full((1, 2, 3), 255, np.uint8), line_width=6.))


word = server.gui.add_text("find", "")
question = server.gui.add_text("ask", "")
button = server.gui.add_button("send")
reply = server.gui.add_markdown("")


@word.on_update
def find(_):
    """A word comes in, and the thing lights up."""
    thing = world.find(word.value)
    light_up([thing] if thing else [])


@button.on_click
def send(_):
    """A question comes in. The agent answers, and we see what it's talking about."""
    reply.content = "..."
    text, note = answer(world, question.value)
    reply.content = f"**{text}**\n\nnotes: {note}"
    things = [world.find(n) for n in world.mentioned(question.value)][:2]
    line = None
    if len(things) == 2 and re.search(r"\bit is\b", note):                     # a distance: show the two closest points
        far, k = things[0]["tree"].query(things[1]["points"])
        line = things[0]["points"][k[far.argmin()]], things[1]["points"][far.argmin()]
    light_up(things, line)


@server.on_client_connect
def start_here(client):
    client.camera.position, client.camera.look_at = (1.55, .1, .85), (.45, 0., .05)


if __name__ == "__main__":
    print(f"{len(centres)} blobs, {(names >= 0).sum()} of them have a name, {len(world.things)} things")
    while True:
        time.sleep(1)
