"""A small world with a known truth: a box drives over the floor, and the camera walks around it.

What it needs:   torch, numpy
What to expect:  how many centimetres are our 3D points wrong, step by step?
                 1. every picture alone     2. the depth repaired with a scale and a shift
                 3. as rigid as possible    And: which movement comes from the camera, and which one from the box?
"""
import numpy as np
import torch

from rigidity import refine, together

F, W, H, PICTURES = 600., 640, 480, 60
rng = np.random.default_rng(27)


def look(eye, at):
    """A camera at `eye` that looks at `at`: three axes (right, down, forward) as the rows of a matrix."""
    forward = (at - eye) / np.linalg.norm(at - eye)
    right = np.cross(forward, [0, 0, 1.])
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(forward, right), forward])


def world():
    """True places [picture, point, 3] in metres; on the box or on the floor; camera places and directions."""
    box = rng.uniform([-1, -.5, 0], [1, .5, 1.1], (30, 3))
    side = rng.integers(0, 3, 30)                                                       # push every point to one side of the box
    box[np.arange(30), side] = np.where(rng.random(30) < .5, np.array([-1, -.5, .02])[side], np.array([1, .5, 1.1])[side])
    floor = np.c_[rng.uniform(-3, 3, (30, 2)), np.zeros(30)]
    X, R, eye = [], [], []
    for u in np.linspace(0, 1, PICTURES):
        turn, spin = np.radians(-35 + 70 * u), np.radians(50 * u)
        eye.append(np.array([6 * np.sin(turn), -6 * np.cos(turn), 2.2]))                # the camera walks around
        R.append(look(eye[-1], np.array([0, 0, .5])))
        drive = np.array([-1.2 + 2.4 * u, .3 * np.sin(3 * u), 0])                       # the box drives and turns
        spin = np.array([[np.cos(spin), -np.sin(spin), 0], [np.sin(spin), np.cos(spin), 0], [0, 0, 1]])
        X.append(np.r_[box @ spin.T + drive, floor])
    return np.array(X), np.arange(60) < 30, np.array(R), np.array(eye)


def film(X, R, eye):
    """What do we get? Pixels with a small error, and a depth like that of a network for single pictures."""
    camera = np.einsum("tij,tpj->tpi", R, X - eye[:, None])
    pixels = F * camera[..., :2] / camera[..., 2:] + rng.normal(0, .5, (*X.shape[:2], 2))
    scale, shift = rng.normal(1, .06, (PICTURES, 1)), rng.normal(0, .15, (PICTURES, 1))  # another mistake in every picture
    return pixels, (camera[..., 2] * scale + shift) * rng.normal(1, .01, X.shape[:2]), camera[..., 2]


def lift(pixels, depth, R, eye):
    """Pixel and depth -> a place in the room of the camera -> a place in the world."""
    camera = np.concatenate([pixels * depth[..., None] / F, depth[..., None]], -1)
    return np.einsum("tji,tpj->tpi", R, camera) + eye[:, None]


def repair(depth, pixels, R, eye, still, rounds=20):
    """One scale and one shift for every picture, so that the points on the floor stay where they are."""
    fixed = depth.copy()
    for _ in range(rounds):
        floor = np.median(lift(pixels, fixed, R, eye)[:, still], 0)                     # one place for the whole film
        goal = np.einsum("tij,tpj->tpi", R, floor[None] - eye[:, None])[..., 2]         # so far away it should be
        for t in range(len(depth)):
            a, b = np.polyfit(depth[t, still], goal[t], 1)
            fixed[t] = a * depth[t] + b
    return fixed


if __name__ == "__main__":
    X, on_box, R, eye = world()
    pixels, depth, true_depth = film(X, R, eye)
    error = lambda P: 100 * np.linalg.norm(P - X, axis=2)[:, on_box].mean()
    jump = lambda P: 100 * np.linalg.norm(np.diff(P, axis=0) - np.diff(X, axis=0), axis=2)[:, on_box].mean()

    alone = lift(pixels, depth, R, eye)
    fixed = lift(pixels, repair(depth, pixels, R, eye, ~on_box), R, eye)
    s = together(torch.tensor(fixed))
    rigid = refine(torch.tensor(fixed), s).numpy()
    print("the points on the box                 wrong by      jump from picture to picture")
    for name, P in (("every picture alone", alone), ("+ a scale and a shift", fixed), ("+ as rigid as possible", rigid)):
        print(f"   {name:24s} {error(P):8.1f} cm {jump(P):12.1f} cm")
    s = s.numpy()
    print(f"do they belong together? box and box {np.median(s[:30, :30]):.2f}, floor and floor {np.median(s[30:, 30:]):.2f}, "
          f"box and floor {np.median(s[:30, 30:]):.2f}")

    a, b = 20, 25                                                                       # scene flow between two pictures
    seen = np.einsum("tij,tpj->tpi", R, rigid - eye[:, None])                           # as the camera sees it
    whole = seen[b] - seen[a]
    camera = np.einsum("ij,pj->pi", R[b], rigid[a] - eye[b]) - seen[a]                  # what a thing that stands still would do
    own = whole - camera
    size = lambda v, who: 100 * np.linalg.norm(v[who], axis=1).mean()
    print(f"\nfrom picture {a} to {b}, an arrow in 3D is so long:")
    print(f"   as the camera sees it:      floor {size(whole, ~on_box):5.1f} cm   box {size(whole, on_box):5.1f} cm")
    print(f"   without the camera motion:  floor {size(own, ~on_box):5.1f} cm   box {size(own, on_box):5.1f} cm"
          f"   (truth: 0.0 and {size(X[b] - X[a], on_box):.1f})")
