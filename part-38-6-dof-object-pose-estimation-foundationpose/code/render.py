"""render.py : a tiny renderer. It throws thousands of coloured points into a small picture; the nearest point wins.

The crop follows the guess, as in FoundationPose: its middle is the guessed place, and its width is 1.2 x the size of the thing.
Every picture has six numbers per pixel: three for the colour, and three for the place, measured from the guessed place.
"""
from pathlib import Path

import numpy as np
import torch

SIZE = 64
DATA_OUT = Path(__file__).resolve().parents[1] / "data" / "out"


class Thing:
    """The points of one scanned thing, in millimetres, around its middle."""

    def __init__(self, path):
        d = np.load(path)
        self.middle = torch.tensor(d["middle"], dtype=torch.float32)
        self.points = torch.tensor(d["points"] / 50, dtype=torch.float32) - self.middle
        self.normal = torch.tensor(d["normal"] / 127, dtype=torch.float32)
        self.colour = torch.tensor(d["colour"] / 255, dtype=torch.float32)
        self.diameter, self.symmetric = float(d["diameter"]), bool(d["symmetric"])


def crop_place(points, t, diameter, f):
    """Where in the crop is a point? u and v from 0 to SIZE. f is the focal length of the camera in pixels."""
    side = 1.2 * diameter * f / t[:, 2]                                   # how large is the crop in the photo?
    centre = f * t[:, :2] / t[:, 2:]
    uv = f * points[..., :2] / points[..., 2:]
    return (uv - centre[:, None]) / side[:, None, None] * SIZE + SIZE / 2


def draw(thing, R, t, crop_t, f, n=None, light=None):
    """Pictures of a thing in many poses (R, t), all at once: B x 6 x SIZE x SIZE."""
    keep = slice(None) if n is None else torch.randperm(len(thing.points))[:n]
    p, normal, colour = thing.points[keep], thing.normal[keep], thing.colour[keep]
    B, N = len(R), len(p)
    x = p @ R.transpose(1, 2) + t[:, None]                                 # x_camera = R x + t
    side = ((normal @ R.transpose(1, 2)) * x).sum(-1) < 0                  # does this point look at the camera?
    uv = crop_place(x, crop_t, thing.diameter, f)
    ij = uv.floor().long()
    ok = side & (ij >= 0).all(-1) & (ij < SIZE).all(-1)
    cell = torch.arange(B)[:, None] * SIZE * SIZE + ij[..., 1] * SIZE + ij[..., 0]
    cell, z, who = cell[ok], x[..., 2][ok], torch.arange(N).expand(B, N)[ok]
    near = torch.full((B * SIZE * SIZE,), 1e9).scatter_reduce_(0, cell, z, "amin")
    first = z <= near[cell] + 1e-3                                         # the nearest point in every pixel
    picture = torch.zeros(B * SIZE * SIZE, 6)
    c = colour[who[first]]
    picture[cell[first], :3] = c if light is None else c * light[cell[first] // (SIZE * SIZE)]
    picture[cell[first], 3:] = x[ok][first]
    picture = picture.reshape(B, SIZE, SIZE, 6).permute(0, 3, 1, 2)
    return picture


def measured_from(picture, t, diameter):
    """The places are measured from the guessed place, in units of the radius. Empty pixels stay zero."""
    full = picture[:, 5:6] > 0
    place = (picture[:, 3:] - t[:, :, None, None]) / (diameter / 2)
    full = full & (place.abs().amax(1, keepdim=True) < 1.5)                # far behind or far in front: not our thing
    return torch.cat([picture[:, :3], place * full], 1)
