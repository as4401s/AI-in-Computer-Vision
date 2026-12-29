"""xray.py : one slice of a CT scan from only 30 X-ray pictures, with the classic formula and with soft blobs.

What it needs:   numpy, opencv-python, torch, and the slice data/ct_slice.jpg (TotalSegmentator data, CC BY 4.0)
What to expect:  about ten minutes. The classic way leaves stripes, the blobs give a smoother picture.
                 The pictures are saved in data/out/xray. This is a teaching example, not a medical tool.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "out" / "xray"
N, PICTURES, BLOBS = 224, 30, 3000
SHOW = [0, 5, 15, 30, 60, 120, 250, 500, 900]                              # save a picture after so many steps

row, column = np.mgrid[:N, :N] - N / 2 + .5
inside = np.hypot(row, column) < N / 2


def xray(slice_, angles):
    """Turns the slice and adds up all pixels along every ray. One X-ray picture of a flat slice is one line."""
    lines = []
    for angle in angles:
        turn = cv2.getRotationMatrix2D((N / 2 - .5, N / 2 - .5), np.degrees(angle), 1)
        lines.append(cv2.warpAffine(slice_.astype(np.float32), turn, (N, N), flags=cv2.INTER_LINEAR).sum(0))
    return np.array(lines)


def back_projection(lines, angles):
    """The classic way: sharpen every line, then smear it back over the slice."""
    sharpen, result = np.abs(np.fft.fftfreq(2 * N)), np.zeros((N, N))
    for line, angle in zip(lines, angles):
        line = np.fft.ifft(np.fft.fft(line, 2 * N) * sharpen).real[:N]
        where = column * np.cos(angle) + row * np.sin(angle) + N / 2 - .5
        result += np.interp(where.ravel(), np.arange(N), line).reshape(N, N)
    return result * np.pi / len(angles)


def xray_of_blobs(blobs, angles):
    """The X-ray picture of a soft blob is a soft hill, so we can calculate it directly, without rays."""
    c, s = blobs["turn"].cos(), blobs["turn"].sin()
    size = (2 * blobs["size"]).exp().clamp(min=.25)
    along, up = angles.cos()[:, None], angles.sin()[:, None]
    width = (along * c + up * s) ** 2 * size[:, 0] + (up * c - along * s) ** 2 * size[:, 1] + .2
    middle = along * blobs["place"][:, 0] + up * blobs["place"][:, 1]
    weight = blobs["density"].exp() * (size[:, 0] * size[:, 1]).sqrt() * 2 * np.pi
    pixel = torch.arange(N) - N / 2 + .5
    hills = torch.exp(-.5 * (pixel - middle[..., None]) ** 2 / width[..., None])
    return ((weight / (2 * np.pi * width).sqrt())[..., None] * hills).sum(1)


def draw(blobs):
    """Adds up all blobs in every pixel of the slice."""
    result, x, y = torch.zeros(N, N), torch.tensor(column).float()[..., None], torch.tensor(row).float()[..., None]
    with torch.no_grad():
        for i in range(0, BLOBS, 250):
            part = {name: value[i:i + 250] for name, value in blobs.items()}
            c, s, size = part["turn"].cos(), part["turn"].sin(), (2 * part["size"]).exp().clamp(min=.25)
            dx, dy = x - part["place"][:, 0], y - part["place"][:, 1]
            far = (dx * c + dy * s) ** 2 / size[:, 0] + (dy * c - dx * s) ** 2 / size[:, 1]
            result += (part["density"].exp() * torch.exp(-.5 * far)).sum(-1)
    return result.numpy()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    truth = cv2.resize(cv2.imread(str(DATA / "ct_slice.jpg"), 0), (N, N), interpolation=cv2.INTER_AREA) / 255. * inside
    quality = lambda picture: float(-10 * np.log10(((picture.clip(0, 1) - truth) ** 2)[inside].mean()))
    save = lambda name, picture: cv2.imwrite(str(OUT / name), (picture.clip(0, 1) * 255).astype(np.uint8))

    angles = np.arange(PICTURES) * np.pi / PICTURES
    lines = xray(truth, angles)
    classic = max((back_projection(lines, side * angles) for side in (1, -1)), key=quality)
    side = 1 if quality(back_projection(lines, angles)) == quality(classic) else -1
    print("classic way, %d X-ray pictures: PSNR %.1f" % (PICTURES, quality(classic)), flush=True)

    # the first blobs lie where the classic picture is bright
    torch.manual_seed(0)
    chance = classic.clip(0, 1) * inside + .02 * inside
    pick = np.random.default_rng(0).choice(N * N, BLOBS, p=(chance / chance.sum()).ravel())
    place = torch.tensor(np.stack([pick % N, pick // N], 1) - N / 2 + .5).float() + torch.rand(BLOBS, 2) - .5
    blobs = dict(place=place, size=torch.full((BLOBS, 2), np.log(2.6)), turn=torch.rand(BLOBS) * 3.14, density=torch.full((BLOBS,), -2.0))
    blobs = {name: value.float().requires_grad_() for name, value in blobs.items()}
    speed = dict(place=.12, size=.02, turn=.02, density=.04)
    tune = torch.optim.Adam([dict(params=[blobs[name]], lr=speed[name]) for name in blobs])
    want, look = torch.tensor(lines).float(), torch.tensor(side * angles).float()

    begin, progress = time.time(), []
    for step in range(SHOW[-1] + 1):
        if step in SHOW:
            picture = draw(blobs) * inside
            save(f"ct_{len(progress):02d}.png", picture)
            progress.append((step, quality(picture)))
            print("step %4d   %4.0f s   PSNR %.1f" % (step, time.time() - begin, progress[-1][1]), flush=True)
        loss = ((xray_of_blobs(blobs, look) - want) ** 2).mean() + .02 * blobs["density"].exp().mean()
        tune.zero_grad()
        loss.backward()
        tune.step()
    save("ct_true.png", truth)
    save("ct_fbp.png", classic)
    cv2.imwrite(str(OUT / "ct_rays.png"), cv2.resize(lines / lines.max() * 255, (N, PICTURES * 4), interpolation=0))
    json.dump(dict(L=progress, fbp=quality(classic), A=PICTURES, n=BLOBS), open(OUT / "ct.json", "w"))
