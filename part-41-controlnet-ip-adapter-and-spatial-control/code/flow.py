"""flow.py : flow matching with straight lines (rectified flow), in four small functions.

Careful: in the last video, step 0 was the clean picture. Here, t = 0 is pure noise, and t = 1 is the picture.

  path(noise, picture, t)    a place on the straight line between them
  loss(net, picture, text)   one training step: in which direction, and how fast?
  guided(net, ...)           classifier-free guidance: ask twice, and go further in the direction of the text
  paint(net, ...)            starts with noise, and walks to a picture

What it needs:   torch
"""
import torch


def at(t, x):
    """One number per picture, in the right shape."""
    return t.reshape(-1, *[1] * (x.dim() - 1))


def path(noise, picture, t):
    return (1 - t) * noise + t * picture


def loss(net, picture, text):
    t = torch.sigmoid(torch.randn(len(picture)))          # the middle more often (logit-normal)
    noise = torch.randn_like(picture)
    x = path(noise, picture, at(t, picture))
    way = picture - noise                                 # on a straight line, it never changes
    return ((net(x, t, text) - way) ** 2).mean()


def guided(net, x, t, text, w):
    two = net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([text, net.no_text(text)]))
    with_text, without = two.chunk(2)
    return without + w * (with_text - without)


@torch.no_grad()
def paint(net, shape, text, steps=25, w=3., keep=None):
    x = torch.randn(shape)                                # nothing but noise
    for i in range(steps):
        t = torch.full((shape[0],), i / steps)
        x = x + guided(net, x, t, text, w) / steps        # a small step in this direction
        if keep is not None:
            keep.append(x.clone())
    return x
