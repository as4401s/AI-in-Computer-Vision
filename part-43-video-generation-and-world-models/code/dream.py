"""dream.py : how good is the imagination, and how fast does it get worse?

  python dream.py        one picture and a list of moves: data/out/dream.png, and a table: how many centimetres is the dream wrong?

A small reader learns to read the positions out of the 128 numbers, so that we can measure in centimetres.
What it needs:   torch, numpy, pillow, and data/out/table.pt (from world_model.py). About two minutes
"""
import numpy as np
import torch
import torch.nn as nn

from table_world import HERE, draw, play
from world_model import D, load


def reader(encoder, steps=600):
    """latent -> finger x, y and puck x, y. It learns from pictures of the real table, never from dreams"""
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    net = nn.Sequential(nn.Linear(D, 256), nn.SiLU(), nn.Linear(256, 4))
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for i in range(steps):
        x, _, s = play(32, 3, rng)
        with torch.no_grad():
            z = encoder(torch.from_numpy(x).flatten(0, 1).permute(0, 3, 1, 2) * 2 - 1)
        loss = (net(z) - torch.from_numpy(s.reshape(-1, 4)).float()).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i == steps * 2 // 3:
            opt.param_groups[0]["lr"] = 4e-4
    return net.eval()


@torch.no_grad()
def dream(encoder, predictor, picture, moves):
    """only the first picture is real. After that, every latent comes from the latent before"""
    z = encoder(torch.from_numpy(picture).permute(0, 3, 1, 2) * 2 - 1)
    out = [z]
    for t in range(moves.shape[1]):
        z = predictor(z, torch.from_numpy(moves[:, t]))
        out.append(z)
    return torch.stack(out, 1)


if __name__ == "__main__":
    from PIL import Image
    encoder, predictor, painter, _ = load("table")
    read = reader(encoder)
    films, moves, states = play(200, 30, np.random.default_rng(11))
    z = dream(encoder, predictor, films[:, 0], moves)
    with torch.no_grad():
        p = read(z).numpy()
        look = read(encoder(torch.from_numpy(films[:, 0]).permute(0, 3, 1, 2) * 2 - 1)).numpy()
        paint = painter(z[:4, :11].flatten(0, 1)).view(4, 11, 3, 64, 64).permute(0, 1, 3, 4, 2).clamp(0, 1).numpy()
    far = lambda a, b: np.linalg.norm(a - b, axis=-1) * 100
    print(f"with open eyes: finger {far(look[:, :2], states[:, 0, :2]).mean():.1f} cm, puck {far(look[:, 2:], states[:, 0, 2:]).mean():.1f} cm")
    for t in (1, 5, 10, 20, 30):
        print(f"after {t:2d} steps in the dream: finger {far(p[:, t, :2], states[:, t, :2]).mean():4.1f} cm, puck {far(p[:, t, 2:], states[:, t, 2:]).mean():4.1f} cm")
    rows = [np.hstack(x) for k in range(4) for x in (films[k, :11], paint[k])]
    Image.fromarray((np.vstack(rows) * 255).astype(np.uint8)).resize((64 * 11 * 2, 64 * 8 * 2), 0).save(HERE / "data/out/dream.png")
