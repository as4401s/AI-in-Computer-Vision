"""vae.py : the compressor. The encoder makes a small thumbnail from a picture (the latent), and the decoder makes a picture from it again.

  picture 128 x 128 x 3 = 49,152 numbers   ->   latent 16 x 16 x 4 = 1,024 numbers   ->   picture 128 x 128 x 3

It learns with four losses:
  pixels       every pixel should be right
  kl           the latents should look like simple noise around zero, not too large and not too far away
  perceptual   another network, that knows pictures, should see the same in both of them
  patch-GAN    a second network looks at small patches and says: real, or from the decoder?

What it needs:   torch, torchvision (only for the perceptual loss, 5 MB from the internet)
What to expect:  this file only prints the shapes. The training is in train_vae.py
"""
import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    """Look at the neighbours twice, and add the result to the input."""
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, a), nn.SiLU(), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1))
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.f(x)


class VAE(nn.Module):
    def __init__(self, n=32, z=4):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, n, 3, padding=1), nn.Conv2d(n, 2 * n, 3, 2, 1), Block(2 * n, 2 * n), nn.Conv2d(2 * n, 4 * n, 3, 2, 1),
                                     Block(4 * n, 4 * n), nn.Conv2d(4 * n, 4 * n, 3, 2, 1), Block(4 * n, 4 * n), nn.GroupNorm(8, 4 * n), nn.SiLU(), nn.Conv2d(4 * n, 2 * z, 3, padding=1))
        up = lambda a, b: nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(a, b, 3, padding=1))
        self.decoder = nn.Sequential(nn.Conv2d(z, 4 * n, 3, padding=1), Block(4 * n, 4 * n), up(4 * n, 4 * n), Block(4 * n, 4 * n), up(4 * n, 2 * n),
                                     Block(2 * n, 2 * n), up(2 * n, n), Block(n, n), nn.GroupNorm(8, n), nn.SiLU(), nn.Conv2d(n, 3, 3, padding=1))

    def encode(self, x):
        """For every place of the latent: the middle, and the logarithm of the spread, squared."""
        middle, log = self.encoder(x).chunk(2, 1)
        return middle, log.clamp(-20, 10)

    def forward(self, x):
        middle, log = self.encode(x)
        z = middle + torch.exp(log / 2) * torch.randn_like(middle)         # a random place inside the spread
        return self.decoder(z), middle, log


def kl(middle, log):
    """How far is it from simple noise with the middle 0 and the spread 1?"""
    return .5 * (middle ** 2 + log.exp() - 1 - log).mean()


class Perceptual(nn.Module):
    """The same picture should wake up the same features in SqueezeNet, a small network that knows a thousand kinds of things."""
    def __init__(self):
        super().__init__()
        from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1
        self.f = squeezenet1_1(weights=SqueezeNet1_1_Weights.DEFAULT).features[:8].eval().requires_grad_(False)
        self.register_buffer("m", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1) * 2 - 1)
        self.register_buffer("s", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1) * 2)

    def forward(self, a, b):
        a, b, d = (a - self.m) / self.s, (b - self.m) / self.s, 0.
        for i, layer in enumerate(self.f):
            a, b = layer(a), layer(b)
            if i in (1, 4, 7):
                d = d + ((F.normalize(a, dim=1) - F.normalize(b, dim=1)) ** 2).sum(1).mean()
        return d


def patch_gan(n=32):
    """The second network: 16 x 16 answers, one for every patch. Above zero: real."""
    c = lambda a, b: [nn.Conv2d(a, b, 4, 2, 1), nn.GroupNorm(8, b), nn.LeakyReLU(.2)]
    return nn.Sequential(nn.Conv2d(3, n, 4, 2, 1), nn.LeakyReLU(.2), *c(n, 2 * n), *c(2 * n, 4 * n), nn.Conv2d(4 * n, 1, 3, padding=1))


def count(net):
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    vae, x = VAE(), torch.randn(1, 3, 128, 128)
    y, middle, log = vae(x)
    print("picture           ", tuple(x.shape), "=", f"{x.numel():,}", "numbers")
    print("latent            ", tuple(middle.shape), "=", f"{middle.numel():,}", "numbers,", x.numel() // middle.numel(), "times fewer")
    print("picture again     ", tuple(y.shape))
    print("patch-GAN         ", tuple(patch_gan()(y).shape), "one answer for every patch")
    print(f"learned numbers: encoder {count(vae.encoder):,}, decoder {count(vae.decoder):,}, patch-GAN {count(patch_gan()):,}")
