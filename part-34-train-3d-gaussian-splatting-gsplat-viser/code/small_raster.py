"""small_raster.py : a small rasteriser for Gaussian splats that can learn, and runs on every processor.

It has the same inputs and outputs as gsplat.rasterization (one camera at a time), so with a CUDA graphics card
you change one line in train.py and use gsplat. There are two versions inside:
  1. pure PyTorch: easy to read, slow
  2. fast_raster.cpp: the same calculation in C++, about 20 times faster. Compile it once:
       g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o fast_raster.so fast_raster.cpp

What it needs:   numpy, torch
"""
import ctypes
from pathlib import Path

import torch

FAST = Path(__file__).with_name("fast_raster.so")
library = ctypes.CDLL(str(FAST)) if FAST.exists() else None


def turn_matrices(q):
    """Quaternions (w, x, y, z) become 3 x 3 tables."""
    w, x, y, z = torch.nn.functional.normalize(q, dim=1).unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)


def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, near=.05):
    """Project, sort, blend. Returns the picture, how solid it is, and notes for the densification."""
    R, t, K = viewmats[0, :3, :3], viewmats[0, :3, 3], Ks[0]
    focal, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    place = means @ R.T + t                                       # 1. project: the middle of every blob
    z = place[:, 2].clamp(min=near)
    x, y = place[:, 0] / z, place[:, 1] / z
    spots = torch.stack([focal * x + cx, focal * y + cy], 1)
    side, up = 1.3 * width / 2 / focal, 1.3 * height / 2 / focal
    x, y = x.clamp(-side, side), y.clamp(-up, up)                 # beside the camera, the formula for the size breaks down
    axes = R @ (turn_matrices(quats) * scales[:, None])           # and its size: J W (turn x sizes)
    a = (focal / z)[:, None] * (axes[:, 0] - x[:, None] * axes[:, 2])
    b = (focal / z)[:, None] * (axes[:, 1] - y[:, None] * axes[:, 2])
    s11, s12, s22 = (a * a).sum(1) + .3, (a * b).sum(1), (b * b).sum(1) + .3
    det = (s11 * s22 - s12 ** 2).clamp(min=1e-8)

    with torch.no_grad():
        reach = 3 * torch.stack([s11, s22], 1).sqrt()
        size = torch.tensor([width, height])
        seen = (place[:, 2] > near) & (spots + reach > 0).all(1) & (spots - reach < size).all(1)
        order = torch.nonzero(seen)[:, 0]
        order = order[torch.argsort(place[order, 2])]             # 2. sort: from near to far
    flat = torch.stack([s22 / det, -s12 / det, s11 / det], 1)     # the turned-around 2 x 2 table
    draw = Fast.apply if library else blend_slowly                # 3. blend
    spots = spots[order]                                          # train.py looks at their pull later
    picture, rest = draw(spots, flat[order], reach[order], opacities[order], colors[order], width, height)
    return picture[None], 1 - rest[None, ..., None], dict(means2d=spots, gaussian_ids=order)


def blend_slowly(spots, flat, reach, opacities, colors, width, height):
    """Alpha blending in pure PyTorch: a long list of all pairs (pixel, blob), sorted by pixel."""
    with torch.no_grad():
        low = (spots - reach - .5).ceil().long()
        high = (spots + reach - .5).floor().long()
        low, high = low.clamp(min=0), torch.minimum(high, torch.tensor([width - 1, height - 1]))
        wide, tall = (high - low + 1).clamp(min=0).unbind(1)
        blob = torch.repeat_interleave(torch.arange(len(spots)), wide * tall)
        first = torch.cumsum(wide * tall, 0) - wide * tall
        inside = torch.arange(len(blob)) - first[blob]
        px, py = low[blob, 0] + inside % wide[blob], low[blob, 1] + inside // wide[blob]
        pixel = py * width + px
        order = torch.argsort(pixel, stable=True)                 # inside a pixel, the blobs stay sorted by distance
        blob, pixel, px, py = blob[order], pixel[order], px[order], py[order]
    dx, dy = px + .5 - spots[blob, 0], py + .5 - spots[blob, 1]
    a, b, c = flat[blob].unbind(1)
    alpha = (opacities[blob] * torch.exp(-.5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy))).clamp(max=.9995)
    left = torch.log1p(-alpha)                                    # light x light x light = a sum of logarithms
    total = torch.cumsum(left, 0) - left
    start = torch.searchsorted(pixel, pixel)                      # the first pair of the same pixel
    light = torch.exp(total - total[start])
    picture = torch.zeros(height * width, colors.shape[1]).index_add(0, pixel, (light * alpha)[:, None] * colors[blob])
    rest = torch.exp(torch.zeros(height * width).index_add(0, pixel, left))
    return picture.view(height, width, -1), rest.view(height, width)


class Fast(torch.autograd.Function):
    """The same with fast_raster.cpp. It calculates the picture, and on the way back all pulls."""

    @staticmethod
    def forward(ctx, spots, flat, reach, opacities, colors, width, height):
        parts = [p.detach().contiguous().float() for p in (*spots.unbind(1), *flat.unbind(1), *reach.unbind(1), opacities, colors)]
        picture, rest = torch.empty(height, width, colors.shape[1]), torch.empty(height, width)
        library.render(len(spots), width, height, colors.shape[1], *map(address, parts), address(picture), address(rest))
        ctx.parts, ctx.rest = parts, rest.clone()
        return picture, rest

    @staticmethod
    def backward(ctx, pull_picture, pull_rest):
        height, width, channels = pull_picture.shape
        n = len(ctx.parts[0])
        pulls, paint = [torch.empty(n) for _ in range(6)], torch.empty(n, channels)
        library.backward(n, width, height, channels, *map(address, ctx.parts), address(ctx.rest),
                         address(pull_picture.contiguous()), address(pull_rest.contiguous()), *map(address, pulls), address(paint))
        return torch.stack(pulls[:2], 1), torch.stack(pulls[2:5], 1), None, pulls[5], paint, None, None


def address(tensor):
    return ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctypes.c_float))
