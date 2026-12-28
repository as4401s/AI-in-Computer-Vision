"""As rigid as possible: points of the same object keep their distances.

What it needs:   torch
What to expect:  three functions for small_world.py and real_desk.py. Run it alone, and it repeats the example from the video

The idea is from SpatialTracker (Xiao and others, CVPR 2024). There, a network learns which points belong together.
Here, we find it out from the tracks: when a distance hardly changes, the two points belong together.
"""
import torch


def together(X, soft=.02):
    """X: [picture, point, 3]. For every pair a number from 0 to 1: do the two points keep their distance?"""
    d = torch.cdist(X, X)                                                 # [picture, point, point]: all distances
    middle = d.median(0).values
    jump = (d - middle).abs().median(0).values                            # how much does this distance usually change?
    return torch.exp(-(jump / (soft * middle.clamp(min=.3))) ** 2 / 2)


def rigid_loss(X, s, rest):
    """The penalty: how far is every distance away from its length at rest?"""
    d = torch.cdist(X, X)
    return (s * (d - rest).abs()).mean()


def refine(measured, s, rounds=400, rigid=30., smooth=6.):
    """Move the points a little, until they are near the measured places, rigid, and without jumps."""
    X = measured.clone().requires_grad_()
    rest = torch.cdist(measured, measured).median(0).values               # the usual distance of every pair
    step = torch.optim.Adam([X], lr=.01)
    for _ in range(rounds):
        near = (X - measured).abs().mean()                                # do not move away from what we have seen
        jumps = (X[2:] - 2 * X[1:-1] + X[:-2]).abs().mean()               # a thing does not change its speed at once
        loss = near + rigid * rigid_loss(X, s, rest) + smooth * jumps
        step.zero_grad()
        loss.backward()
        step.step()
    return X.detach()


if __name__ == "__main__":
    X = torch.tensor([[[0., 0, 0], [3, 4, 0]], [[1, 0, 0], [4, 4, 0]], [[1, 0, 0], [7, 8, 0]]])
    print("the distance of the two points in three pictures:", torch.cdist(X, X)[:, 0, 1].tolist())
    for i in (1, 2):
        now = X[[i]]
        print(f"   picture {i + 1}: penalty |{torch.dist(*now[0]):.0f} - 5| = {(torch.dist(*now[0]) - 5).abs():.0f}")
