"""CoTracker3 on your own film. SHOWN, NOT RUN: we did not run this file for the video.

Why not:         the code and the weights have the licence CC BY-NC 4.0 (December 2026): no commercial use.
                 For our own tests we use BootsTAPIR (Apache 2.0), see point_model.py and follow_points.py
What it needs:   torch, imageio[ffmpeg]; torch.hub fetches the code and the weights. A graphics card helps a lot
What to expect:  the places of 10 x 10 points in every picture, and whether each point can be seen there

The calls follow the README of facebookresearch/co-tracker (read on 28 December 2026).
"""
import sys

import imageio.v3 as iio
import torch


def read(path):
    """The film as numbers: [1, picture, colour, row, column]."""
    return torch.tensor(iio.imread(path, plugin="FFMPEG")).permute(0, 3, 1, 2)[None].float()


def whole_film(film, grid=10):
    """Offline: the network looks at all pictures at once. This is the best way for a point that is hidden for a long time."""
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
    places, seen = model(film, grid_size=grid)
    return places, seen


def window_by_window(film, grid=10):
    """Online: a window of 16 pictures moves on by 8. So it also works for a camera that runs all day."""
    model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")
    model(video_chunk=film, is_first_step=True, grid_size=grid)
    for start in range(0, film.shape[1] - model.step, model.step):
        places, seen = model(video_chunk=film[:, start:start + model.step * 2])
    return places, seen


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("python cotracker3_tool.py my_film.mp4      (please read the licence first)")
    places, seen = window_by_window(read(sys.argv[1]))
    print("places [film, picture, point, x and y]:", tuple(places.shape), "   seen:", tuple(seen.shape))
