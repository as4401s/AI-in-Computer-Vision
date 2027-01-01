"""
Where did the network look? Grad-CAM in a few lines   (Video 55)

What it does:  1. keeps the last 512 small maps of ResNet-18 (7 x 7 places each) while the picture goes through,
               2. asks for one word, for example "church": how strongly does each map push this word up? (the gradient, averaged over the 49 places)
               3. adds the maps up with these weights, and throws the negative part away.
               Then it makes the 7 x 7 map as big as the picture and lays it over it as a heat map.
What it needs: torch, torchvision, opencv-python, pillow, numpy.
Run:           python gradcam.py PHOTO "church"        (without a word: the best answer of the network)
What you see:  a file gradcam.jpg, and the three places with the highest numbers.
"""
import sys

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image

from tiny_change import MEAN, STD, WORDS, picture


def grad_cam(net, last, x, which):
    """net: the network, last: its last layer with maps, x: one picture (1 x 3 x H x W), which: the number of the answer."""
    kept = {}
    hook = last.register_forward_hook(lambda layer, inp, out: kept.update(maps=out))
    score = net(x)[0, which]                                    # the score before softmax
    hook.remove()
    maps = kept["maps"]                                         # 1 x 512 x 7 x 7
    push = torch.autograd.grad(score, maps)[0]                  # how much does the score change with every number in the maps?
    weight = push.mean((2, 3), keepdim=True)                    # one weight for every map
    heat = torch.relu((weight * maps).sum(1))[0]                # add up, keep only what speaks for the answer
    return (heat / heat.max().clamp(min=1e-9)).detach().numpy(), weight[0, :, 0, 0].detach().numpy(), maps[0].detach().numpy()


def paint(photo, heat):
    """photo: H x W x 3 (0 to 255), heat: 7 x 7 (0 to 1)."""
    big = cv2.resize(heat, photo.shape[1::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)
    colour = cv2.applyColorMap((big * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    return (photo * (1 - .6 * big[..., None]) + colour * .6 * big[..., None]).round().astype(np.uint8)


if __name__ == "__main__":
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
    x = picture(sys.argv[1])
    scores = net(((x - MEAN) / STD)[None])[0].softmax(0)
    which = WORDS.index(sys.argv[2]) if len(sys.argv) > 2 else int(scores.argmax())
    print("the best answers:", ", ".join(f"{WORDS[i]} {scores[i]:.0%}" for i in scores.topk(2).indices))
    heat, _, _ = grad_cam(net, net.layer4, ((x - MEAN) / STD)[None], which)
    print("heat map for:", WORDS[which])
    print(heat.round(1))
    photo = (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(np.hstack([photo, paint(photo, heat)])).save("gradcam.jpg")
