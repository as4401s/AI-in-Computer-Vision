"""tokens.py : how many spacetime tokens has a film, and how much work is attention?

  python tokens.py               81 frames of 480 x 832 pixels, as in Wan 2.1
  python tokens.py 17 256 448    our own small clip

What it needs:   nothing but Python
"""
import sys


def latent(frames, height, width, t=4, s=8):
    """the 3D causal VAE: the first frame alone, and then every 4 frames together. In space: 8 times smaller"""
    return 1 + (frames - 1) // t, height // s, width // s


def tokens(frames, height, width, patch=2):
    """the transformer reads the latent in small tiles of 2 x 2"""
    t, h, w = latent(frames, height, width)
    return t, (h // patch) * (w // patch)


if __name__ == "__main__":
    f, h, w = map(int, sys.argv[1:4]) if len(sys.argv) > 3 else (81, 480, 832)
    lt, lh, lw = latent(f, h, w)
    t, s = tokens(f, h, w)
    raw, small = f * h * w * 3, lt * lh * lw * 16
    print(f"the film          {f} frames x {h} x {w} x 3 colours = {raw:,} numbers")
    print(f"the latent        {lt} x {lh} x {lw} x 16 channels = {small:,} numbers, {raw / small:.0f} times fewer")
    print(f"the tokens        {t} time steps x {s:,} tiles = {t * s:,} spacetime tokens")
    full, space, time = (t * s) ** 2, t * s ** 2, s * t ** 2
    print(f"full attention    every token looks at every token: {t * s:,} x {t * s:,} = {full:,} looks")
    print(f"factorised        first inside of every time step:  {t} x {s:,} x {s:,} = {space:,}")
    print(f"                  then along the time:              {s:,} x {t} x {t} = {time:,}")
    print(f"                  together {space + time:,}, {full / (space + time):.1f} times less work")
