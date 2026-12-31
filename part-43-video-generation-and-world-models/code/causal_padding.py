"""causal_padding.py : a filter over time that never looks into the future.

  python causal_padding.py

A normal filter of size 3 looks at the frame before, at this frame, and at the frame after it.
A causal filter looks at this frame and at the two frames before it. All the padding is at the start.
What it needs:   torch
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv3d(nn.Conv3d):
    """a 3D filter: time x height x width. In space it is a normal filter, in time it only looks back."""

    def __init__(self, c_in, c_out, size=3):
        super().__init__(c_in, c_out, size, padding=(0, size // 2, size // 2))
        self.before = size - 1  # so many empty frames come first

    def forward(self, x):  # x: films x channels x time x height x width
        return super().forward(F.pad(x, (0, 0, 0, 0, self.before, 0)))


def by_hand():
    """five frames, and in every frame we follow only one pixel"""
    film = torch.tensor([1.0, 2, 3, 4, 5]).view(1, 1, 5)
    changed = torch.tensor([1.0, 2, 3, 4, 50]).view(1, 1, 5)     # only the last frame is another one
    third = torch.ones(1, 1, 3) / 3                              # the filter: the mean of three frames
    show = lambda x: "  ".join(f"{v:5.2f}" for v in x.flatten().tolist())
    print("the film                    ", show(film))
    print("normal padding  (1 and 1)   ", show(F.conv1d(F.pad(film, (1, 1)), third)))
    print("causal padding  (2 and 0)   ", show(F.conv1d(F.pad(film, (2, 0)), third)))
    print("the last frame is changed to 50:")
    print("normal padding  (1 and 1)   ", show(F.conv1d(F.pad(changed, (1, 1)), third)), "  <- frame 4 has changed, too")
    print("causal padding  (2 and 0)   ", show(F.conv1d(F.pad(changed, (2, 0)), third)), "  <- only frame 5 has changed")


def in_3d():
    torch.manual_seed(0)
    film = torch.rand(1, 3, 9, 32, 32)                           # 9 frames
    other = film.clone()
    other[:, :, 5:] = torch.rand(1, 3, 4, 32, 32)                # frames 6 to 9 are other pictures
    for name, conv in (("normal", nn.Conv3d(3, 8, 3, padding=1)), ("causal", CausalConv3d(3, 8, 3))):
        change = (conv(film) - conv(other)).abs().amax((0, 1, 3, 4))
        print(f"{name} 3D filter: frames that have changed:", [t + 1 for t in range(9) if change[t] > 1e-6])
    one = CausalConv3d(3, 8, 3)(film[:, :, :1])
    print("a film of one frame works, too:", tuple(one.shape), " so the same network can read a photo")


if __name__ == "__main__":
    by_hand()
    in_3d()
