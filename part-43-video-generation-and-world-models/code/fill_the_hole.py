"""fill_the_hole.py : a ball rolls over a table, and the middle of the film is hidden. Where does V-JEPA 2 expect the ball?

  python fill_the_hole.py          all 16 films in data/ball_films, and a picture for film 11: data/out/hole.png

One film is a strip of 17 pictures of 256 x 256 pixels: 16 moments, and the table without a ball. We made them in 3D ourselves.
The encoder never gets the hidden tokens. The predictor says which numbers should be there.
Then we ask: do these numbers look like a ball? What "like a ball" means, we measure outside of the hole.
What it needs:   torch, transformers, numpy, pillow. It downloads V-JEPA 2 one time (1.3 GB, MIT licence). About ten minutes without a graphics card
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import VJEPA2Model

HERE = Path(__file__).resolve().parent.parent
ROWS, COLS = slice(4, 12), slice(5, 11)                  # the hole: 8 x 6 of the 16 x 16 places, in all 8 time steps


def read(path):
    strip = np.asarray(Image.open(path).convert("RGB"))
    return np.stack([strip[:, i * 256:(i + 1) * 256] for i in range(17)])


def ready(pictures):
    """numbers with the mean and the spread that the network knows from its training"""
    x = torch.from_numpy(pictures.copy()).permute(0, 3, 1, 2)[None].float() / 255
    return (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def encode(encoder, x, keep=None):
    """film -> one row of 1,024 numbers for every token. With keep, all the other tokens are taken out before the first layer"""
    h = encoder.embeddings(x)
    place = None
    if keep is not None:
        h, place = h[:, keep], keep[None]
    for layer in encoder.layer:
        h = layer(h, place)[0]
    return encoder.layernorm(h)


def guess(model, x, hidden):
    """the predictor gets the tokens that are left, and the places of the hidden ones"""
    keep, miss = torch.where(~hidden)[0], torch.where(hidden)[0]
    full = torch.zeros(1, len(hidden), 1024)
    full[:, keep] = encode(model.encoder, x, keep).float()
    return model.predictor(encoder_hidden_states=full, context_mask=[keep[None]], target_mask=[miss[None]]).last_hidden_state[0].float()


def smooth(m, k=(0.24, 0.52, 0.24)):
    for axis in (0, 1):
        p = np.pad(m, [(1, 1) if i == axis else (0, 0) for i in (0, 1)], mode="edge")
        m = sum(w * np.take(p, np.arange(m.shape[axis]) + i, axis) for i, w in enumerate(k))
    return m


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    model = VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256").eval()
    count = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    print(f"encoder {count(model.encoder):.0f} million, predictor {count(model.predictor):.0f} million learned numbers")
    hidden = torch.zeros(8, 16, 16, dtype=torch.bool)
    hidden[:, ROWS, COLS] = True
    hidden = hidden.flatten()
    sideways, updown, true_col, said_col = [], [], [], []
    for k, path in enumerate(sorted((HERE / "data/ball_films").glob("*.jpg"))):
        p = read(path)
        film, empty = ready(p[:16]), ready(np.repeat(p[16:], 16, 0))
        ball = (np.abs(p[:16].astype(int) - p[16].astype(int)).max(-1) > 40).reshape(8, 2, 16, 16, 16, 16).max((1, 3, 5))      # which places really have the ball
        norm = lambda h: F.layer_norm(h.float(), (1024,))[0].view(8, 16, 16, 1024)
        change = norm(encode(model.encoder, film)) - norm(encode(model.encoder, empty))
        seen = torch.from_numpy(ball) & ~hidden.view(8, 16, 16)
        like = change[seen].mean(0)                                                    # "like a ball", measured where everybody can see it
        d = (guess(model, film, hidden) - guess(model, empty, hidden)).view(8, 8, 6, 1024)
        score = (d @ like / (like @ like)).numpy()                                     # 0: like the empty table, 1: like a ball
        for t in range(8):
            real = ball[t, ROWS, COLS]
            if real.any():
                w = np.clip(score[t] - np.percentile(score[t], 80), 0, None)
                w /= w.sum()
                r, c = np.nonzero(real)
                said = (w * np.arange(8)[:, None]).sum(), (w * np.arange(6)).sum()
                sideways.append(abs(said[1] - c.mean())), updown.append(abs(said[0] - r.mean())), true_col.append(c.mean()), said_col.append(said[1])
        print(f"film {k:2d}: done", flush=True)
        if k == 11:
            soft = np.stack([smooth(m - np.median(m)) for m in score])                 # only for the picture: without the mean brightness, and a bit smoother
            show = (np.clip(soft / np.maximum(0.12, soft.max((1, 2), keepdims=True)), 0, 1) * 255).astype(np.uint8)
            rows = []
            for t in range(8):
                a = p[2 * t].copy()
                a[64:192, 80:176] = np.asarray(Image.fromarray(show[t]).resize((96, 128), 0))[..., None]
                rows.append(np.vstack([p[2 * t], a]))
            (HERE / "data/out").mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.hstack(rows)).save(HERE / "data/out/hole.png")
    print(f"{len(sideways)} moments with the ball in the hole. The guess is wrong by {np.mean(sideways):.1f} tubes sideways, and {np.mean(updown):.1f} up or down")
    print(f"distance from the real place: {np.mean(np.hypot(sideways, updown)):.2f} tubes")
    print(f"real place and guessed place go together: correlation {np.corrcoef(true_col, said_col)[0, 1]:.2f}")
