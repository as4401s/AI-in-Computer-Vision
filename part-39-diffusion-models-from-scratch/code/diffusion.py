"""diffusion.py : the whole mathematics of a diffusion model, in four small functions.

  noisy(x0, t, e)     covers a clean picture with noise, in one jump to step t
  loss(net, x0)       one training step: which noise did we add?
  ddpm(net, ...)      starts with pure noise and cleans it, 1,000 small steps, with a little new noise in every step
  ddim(net, ...)      the same network, but only 50 (or 10) large steps, without new noise

What it needs:   torch
"""
import torch

T = 1000                             # the number of steps
beta = torch.linspace(1e-4, .02, T)  # how much noise in every step (Ho and others, 2020)
alpha = 1 - beta
bar = torch.cumprod(alpha, 0)        # how much of the picture is left after t steps


def at(values, t, x):
    """One number per picture, in the right shape."""
    return values[t].reshape(-1, *[1] * (x.dim() - 1))


def noisy(x0, t, e):
    """x_t = sqrt(bar) * x0 + sqrt(1 - bar) * e"""
    return at(bar, t, x0).sqrt() * x0 + (1 - at(bar, t, x0)).sqrt() * e


def loss(net, x0, label=None):
    t = torch.randint(0, T, (len(x0),))     # a random step for every picture
    e = torch.randn_like(x0)                # the noise that we add
    guess = net(noisy(x0, t, e), t, label)  # which noise was it?
    return ((guess - e) ** 2).mean()        # how wrong is it?


def guided(net, x, t, label, guidance):
    """Ask the network with the label and without it, and go further in the direction of the label."""
    if label is None:
        return net(x, t)
    with_label = net(x, t, label)
    if guidance == 1:
        return with_label
    without = net(x, t)
    return without + guidance * (with_label - without)


@torch.no_grad()
def ddpm(net, shape, label=None, guidance=1., keep=None):
    x = torch.randn(shape)                               # nothing but noise
    for i in reversed(range(T)):
        t = torch.full((shape[0],), i)
        e = guided(net, x, t, label, guidance)           # which noise do you see?
        x = x - beta[i] / (1 - bar[i]).sqrt() * e        # take a little of it away
        x = x / alpha[i].sqrt()
        if i > 0:
            x = x + beta[i].sqrt() * torch.randn(shape)  # and add a little new noise
        if keep is not None:
            keep.append(x.clone())
    return x


@torch.no_grad()
def ddim(net, shape, steps=50, label=None, guidance=1., keep=None, start=None):
    x = torch.randn(shape) if start is None else start
    times = torch.linspace(T - 1, 0, steps).long().tolist() + [-1]
    for i, j in zip(times[:-1], times[1:]):
        e = guided(net, x, torch.full((shape[0],), i), label, guidance)
        x0 = (x - (1 - bar[i]).sqrt() * e) / bar[i].sqrt()  # what would the clean picture be?
        b = bar[j] if j >= 0 else torch.tensor(1.)
        x = b.sqrt() * x0 + (1 - b).sqrt() * e              # and jump to a much cleaner step
        if keep is not None:
            keep.append((x0.clone(), x.clone()))
    return x
