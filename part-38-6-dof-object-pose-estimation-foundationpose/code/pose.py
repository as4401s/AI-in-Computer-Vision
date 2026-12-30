"""pose.py : small tools for positions and rotations. NumPy and torch only.

A pose has two parts: R, a 3 x 3 matrix (how is the thing turned?), and t, three numbers (where is it?).
A point of the thing goes to the camera like this:   x_camera = R x + t
"""
import numpy as np
import torch


def six_to_matrix(six):
    """Six numbers become a rotation: two arrows, made square to each other. The third arrow follows."""
    a, b = six[..., :3], six[..., 3:]
    x = torch.nn.functional.normalize(a, dim=-1)  # make it 1 long
    b = b - (x * b).sum(-1, keepdim=True) * x     # take away the same direction
    y = torch.nn.functional.normalize(b, dim=-1)  # make it 1 long, too
    z = torch.linalg.cross(x, y)                  # at a right angle to both
    return torch.stack([x, y, z], -1)


def axis_angle(v):
    """Three numbers become a rotation: the direction is the axis, the length is the angle (Rodrigues)."""
    angle = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    x, y, z = (v / angle).unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape[:-1], 3, 3)
    s, c = angle.sin()[..., None], angle.cos()[..., None]
    return torch.eye(3) + s * K + (1 - c) * K @ K


def to_axis_angle(R):
    """The way back: from a matrix to axis times angle (for angles below 180 degrees)."""
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    s = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    c = ((R.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) / 2).clamp(-1, 1)
    return v / s * torch.atan2(s, c)


def angle_between(A, B):
    """How many degrees lie between two rotations?"""
    c = ((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def ball():
    """42 directions around a thing: the corners of an icosahedron, and the middle of its 30 edges."""
    g = (1 + 5 ** .5) / 2
    p = np.array([[0, a, b * g] for a in (-1, 1) for b in (-1, 1)])
    p = np.concatenate([p, p[:, [1, 2, 0]], p[:, [2, 0, 1]]])
    p = p / np.linalg.norm(p, axis=1, keepdims=True)
    near = [(i, j) for i in range(12) for j in range(i) if np.linalg.norm(p[i] - p[j]) < 1.1]
    middle = np.array([p[i] + p[j] for i, j in near])
    return np.concatenate([p, middle / np.linalg.norm(middle, axis=1, keepdims=True)])


def guesses(turns=12):
    """From each of the 42 directions we look at the thing, and turn the picture 12 times: 504 rotations."""
    out = []
    for d in ball():
        z = -d                                                          # the camera looks at the middle
        x = np.cross(z, [0, 0, 1] if abs(z[2]) < .9 else [0, 1, 0])
        x = x / np.linalg.norm(x)
        look = np.stack([x, np.cross(z, x), z])                         # the three axes of the camera
        for k in range(turns):
            a = 2 * np.pi * k / turns
            out.append(np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ look)
    return torch.tensor(np.array(out), dtype=torch.float32)
