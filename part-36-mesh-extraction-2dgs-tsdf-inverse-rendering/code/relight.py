"""relight.py : inverse rendering. From pictures of a vase to its true colour (albedo), its roughness, and the light.

What it needs:   numpy, opencv-python, torch
What to expect:  about a minute. We draw 24 pictures of a painted vase with one lamp, so we know the truth. Then the
                 computer starts with a grey vase and a wrong lamp, and finds colour, roughness and lamp by comparing.
                 The pictures of the skin (textures) are saved in data/out/vase.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import normalize

OUT = Path(__file__).resolve().parents[1] / "data" / "out" / "vase"
HIGH, ROUND, PICTURES = 128, 256, 24
SHOW = [0, 10, 30, 60, 120, 250, 500, 1000]


def radius(h):
    """The shape of the vase: how wide it is at the height h, 0 to 1."""
    return .30 + .17 * np.sin(np.pi * (h * 1.25 + .02)) + .05 * h ** 6


def vase():
    """Places and normals of all points on the skin [height, around, 3]."""
    h, a = np.meshgrid((np.arange(HIGH) + .5) / HIGH, (np.arange(ROUND) + .5) / ROUND * 2 * np.pi, indexing="ij")
    r, slope = radius(h), (radius(h + 1e-3) - radius(h - 1e-3)) / 2e-3
    places = np.stack([r * np.cos(a), 1.3 * h, r * np.sin(a)], -1)
    normals = np.stack([np.cos(a), -slope / 1.3, np.sin(a)], -1)
    return torch.tensor(places).float(), normalize(torch.tensor(normals).float(), dim=2)


def painting():
    """The true colours: blue leaves on a warm white vase, and two red rings."""
    p = np.full((HIGH, ROUND, 3), (.86, .80, .68), np.float32)
    for i in range(8):
        x = i * 32 + 16
        for side in (-1, 1):
            for k in range(3):
                cv2.ellipse(p, (x + side * 7, 44 + 16 * k), (9, 4), -35 * side, 0, 360, (.12, .26, .62), -1, cv2.LINE_AA)
        cv2.line(p, (x, 30), (x, 92), (.10, .38, .30), 2, cv2.LINE_AA)
        cv2.circle(p, (x, 96), 6, (.85, .55, .10), -1, cv2.LINE_AA)
    for y in (16, 112):
        cv2.line(p, (0, y), (ROUND, y), (.70, .14, .10), 5, cv2.LINE_AA)
    return torch.tensor(p.clip(.02, .95))


def shade(albedo, rough, lamp, strength, around, normals, looks):
    """Physically based colour (not a metal): matt light plus a bright spot. looks = the direction to the camera."""
    lamp = normalize(lamp, dim=0)
    half = normalize(lamp + looks, dim=-1)
    nl, nv = (normals @ lamp).clamp(min=0), (normals * looks).sum(-1).clamp(min=1e-3)
    nh, vh = (normals * half).sum(-1).clamp(min=0), (looks * half).sum(-1).clamp(min=0)
    a2 = rough ** 4
    spot = a2 / (np.pi * (nh ** 2 * (a2 - 1) + 1) ** 2)                    # how many small mirrors look the right way
    k = (rough + 1) ** 2 / 8
    hide = 1 / ((nv * (1 - k) + k) * (nl * (1 - k) + k)) / 4               # small mirrors hide each other
    mirror = .04 + .96 * (1 - vh) ** 5
    return albedo * (strength * nl + around)[..., None] + (spot * hide * mirror * nl * strength * np.pi)[..., None]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    save = lambda name, x: cv2.imwrite(str(OUT / name), (x.detach().clamp(0, 1).numpy() ** (1 / 2.2) * 255).round().astype(np.uint8)[::-1, :, ::-1])
    places, normals = vase()
    truth = dict(albedo=painting(), rough=torch.tensor(.35), lamp=torch.tensor([.75, .55, .60]), strength=torch.tensor(.85), around=torch.tensor(.12))
    angle = torch.arange(PICTURES) / PICTURES * 2 * np.pi
    eyes = torch.stack([2.6 * angle.cos(), 1.0 + .5 * (3 * angle).sin(), 2.6 * angle.sin()], 1)
    looks = [normalize(e - places, dim=2) for e in eyes]
    seen = [(normals * v).sum(-1) > .15 for v in looks]                    # only the side that looks to the camera
    photos = [shade(truth["albedo"], truth["rough"], truth["lamp"], truth["strength"], truth["around"], normals, v) for v in looks]
    photos = [(p + .01 * torch.randn_like(p)).clamp(0, 1) for p in photos]
    baked = sum(p * s[..., None] for p, s in zip(photos, seen)) / sum(seen)[..., None]
    save("albedo_true.png", truth["albedo"])
    save("baked.png", baked)                                               # the mean photo: the light is painted into the colour

    # the guess: a grey vase, not very smooth, and a lamp on the wrong side
    guess = dict(albedo=torch.zeros(HIGH, ROUND, 3), rough=torch.tensor(.5), lamp=torch.tensor([-.3, .8, .5]),
                 strength=torch.tensor(0.), around=torch.tensor(-1.))
    guess = {k: v.requires_grad_() for k, v in guess.items()}
    real = lambda: dict(albedo=guess["albedo"].sigmoid(), rough=guess["rough"].sigmoid(), lamp=guess["lamp"],
                        strength=guess["strength"].exp(), around=guess["around"].exp())
    tune = torch.optim.Adam([dict(params=[guess["albedo"]], lr=.25), dict(params=[v for k, v in guess.items() if k != "albedo"], lr=.02)])
    log = []
    for step in range(SHOW[-1] + 1):
        now = real()
        if step in SHOW:
            with torch.no_grad():
                turn = float(torch.rad2deg(torch.arccos((normalize(now["lamp"], dim=0) * normalize(truth["lamp"], dim=0)).sum().clamp(-1, 1))))
                wrong = float((now["albedo"] - truth["albedo"]).abs().mean())
            log.append(dict(step=step, albedo=wrong, lamp=normalize(now["lamp"], dim=0).tolist(), turn=turn,
                                **{k: now[k].item() for k in ("rough", "strength", "around")}))
            save(f"albedo_{len(log) - 1}.png", now["albedo"])
            print("step %4d   albedo wrong by %.3f   lamp wrong by %5.1f degrees   roughness %.2f" % (step, wrong, turn, now["rough"].item()), flush=True)
        loss = 0
        for i in np.random.choice(PICTURES, 6, replace=False):             # 1. render  2. compare
            picture = shade(**now, normals=normals, looks=looks[i])
            loss = loss + ((picture.clamp(max=1) - photos[i])[seen[i]]).abs().mean()
        tune.zero_grad()
        loss.backward()                                                    # 3. go back
        tune.step()
    print("the truth:  lamp %s, roughness %.2f, strength %.2f" % (np.round(normalize(truth["lamp"], dim=0).tolist(), 2), truth["rough"], truth["strength"]))
    print("found:      lamp %s, roughness %.2f, strength %.2f" % (np.round(log[-1]["lamp"], 2), log[-1]["rough"], log[-1]["strength"]))
    print("mean mistake of the mean photo as a colour: %.3f, of the albedo that we found: %.3f" % (float((baked - truth["albedo"]).abs().mean()), log[-1]["albedo"]))
    (OUT / "log.json").write_text(json.dumps(dict(log=log, lamp=normalize(truth["lamp"], dim=0).tolist(), rough=.35, baked=float((baked - truth["albedo"]).abs().mean()))))
