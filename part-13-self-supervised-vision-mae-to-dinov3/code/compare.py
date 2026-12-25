"""The same test for everybody: how good are the 20 nearest neighbours?

What it does : compares raw pixels, a network with random weights, our own three small networks (if you have trained them),
               and two large trainings that also never saw a name: DINO (2021) and DINOv2 (2023), both as a small Vision Transformer
What it needs: torch, timm, numpy, STL-10 (load_stl10.py). Downloads two networks with about 85 MB each
Run          : python code/compare.py
"""
import timm
import torch
from torch.nn import functional as F

from load_stl10 import DATA, names, photos
from small_vit import SmallViT, describe, neighbours

LARGE = {"DINO, small ViT, 1.3 million photos": ("vit_small_patch16_224.dino", 224), "DINOv2, small ViT, 142 million photos": ("vit_small_patch14_dinov2.lvd142m", 224)}


@torch.no_grad()
def large_tokens(name, size, x):
    """The class token of a trained network for every photo. The photos are made larger first."""
    model = timm.create_model(name, pretrained=True, num_classes=0, img_size=size).eval()
    mean, spread = [torch.tensor(v).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    z = []
    for part in x.split(100):
        big = F.interpolate(part.float() / 255, size=(size, size), mode="bicubic", align_corners=False)
        with torch.autocast("cpu", torch.bfloat16):
            z.append(model.forward_features((big - mean) / spread)[:, 0].float())
    return F.normalize(torch.cat(z), dim=1)


if __name__ == "__main__":
    train_x, test_x = [torch.from_numpy(photos(n)) for n in ("train", "test")]
    train_y, test_y = [torch.from_numpy(names(n)) for n in ("train", "test")]
    test = lambda a, b: neighbours(a, train_y, b, test_y)

    pixels = [F.normalize((p := F.avg_pool2d(x.float(), 4).flatten(1)) - p.mean(dim=0), dim=1) for x in (train_x, test_x)]
    print(f"raw pixels                                right for {test(*pixels):.1f} %", flush=True)
    torch.manual_seed(0)
    print(f"small ViT with random weights             right for {test(*[describe(net, x) for net in [SmallViT()] for x in (train_x, test_x)]):.1f} %", flush=True)
    for text, file, part in (("our masked autoencoder", "masked.pt", "encoder"), ("our contrastive learning", "contrastive.pt", None), ("our tiny DINO", "tiny_dino_normal.pt", "body")):
        if (DATA.parent / file).exists():
            state = torch.load(DATA.parent / file, weights_only=True)
            net = SmallViT()
            net.load_state_dict(state[part] if part else state)
            print(f"{text:41s} right for {test(describe(net, train_x), describe(net, test_x)):.1f} %", flush=True)
    for text, (name, size) in LARGE.items():
        print(f"{text:41s} right for {test(large_tokens(name, size, train_x), large_tokens(name, size, test_x)):.1f} %", flush=True)
