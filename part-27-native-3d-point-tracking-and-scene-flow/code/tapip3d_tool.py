"""TAPIP3D on the desk film. The first half (prepare) runs on every computer. The second half is SHOWN, NOT RUN.

Why not:         TAPIP3D has a free licence (Apache 2.0, read on 28 December 2026), but it needs a graphics card with CUDA:
                 a small part of its code (pointops2) must be compiled for one.
                 SpatialTrackerV2 has the licence CC BY-NC 4.0 (December 2026): research yes, business no
What it needs:   numpy, opencv-python, and the desk film (see data/README.md)
What to expect:  data/results/desk_for_tapip3d.npz with the film, the depth, the lens, and the place of the camera in every picture.
                 With all four, the tracker works in one common world, and the camera motion is gone

The names in the file follow the README of zbw001/TAPIP3D (read on 28 December 2026).
"""
import pathlib

import numpy as np

from real_desk import CX, CY, FX, FY, desk

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "data/results"


def prepare(film, depth, R, eye):
    """One file for the tracker. R and eye say where the camera is; the tracker wants the way back, from the world to the camera."""
    n = len(film)
    lens = np.repeat(np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], np.float32)[None], n, 0)
    back = np.repeat(np.eye(4, dtype=np.float32)[None], n, 0)
    back[:, :3, :3] = R.transpose(0, 2, 1)
    back[:, :3, 3] = -np.einsum("tji,tj->ti", R, eye)
    return dict(video=np.array(film)[..., ::-1].astype(np.uint8), depths=depth.astype(np.float32), intrinsics=lens, extrinsics=back)


if __name__ == "__main__":
    film, depth, R, eye = desk()
    data = prepare(film, depth, R, eye)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "desk_for_tapip3d.npz", **data)
    print({name: value.shape for name, value in data.items()})
    print("Then, in the folder of TAPIP3D, on a computer with a graphics card:")
    print("python inference.py --input_path desk_for_tapip3d.npz --checkpoint checkpoints/tapip3d_final.pth --resolution_factor 2")
