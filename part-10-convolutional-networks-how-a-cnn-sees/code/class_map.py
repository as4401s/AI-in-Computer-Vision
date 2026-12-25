"""ResNet-18 as one large stamp: slide the whole network over a picture and ask "what is here?" at every place.

What it does : turns the last layer of ResNet-18 into a 1 x 1 convolution, so that it answers for every place, not only once
What it needs: numpy, torch, torchvision, opencv-python. Downloads ResNet-18 (45 MB) in the first run
What to expect: two things on one conveyor belt, two hot spots at the right places. Nobody taught the network to find places
Run          : python code/class_map.py
"""
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from grad_cam import DATA, NAMES, WEIGHTS, heat, prepare


def class_map(model, x):
    """Percent for all 1,000 names at every place."""
    with torch.no_grad():
        maps = nn.Sequential(*list(model.children())[:-2])(x)
        maps = nn.functional.avg_pool2d(maps, 3, stride=1, padding=1)
        scores = nn.functional.conv2d(maps, model.fc.weight[:, :, None, None], model.fc.bias)
    return scores.softmax(dim=1)[0].numpy()


if __name__ == "__main__":
    model = resnet18(weights=WEIGHTS).eval()
    for file, names in (("belt_1.jpg", ("Granny Smith", "bell pepper")), ("belt_2.jpg", ("pineapple",))):
        photo = cv2.imread(str(DATA / file))
        p = class_map(model, prepare(photo))
        print(file, photo.shape, "-> map", p.shape)
        for name in names:
            m = p[NAMES.index(name)]
            i, j = np.unravel_index(m.argmax(), m.shape)
            print(f"  {name:12s} {100 * m.max():.0f} % at pixel x = {round((j + .5) * photo.shape[1] / m.shape[1])}, y = {round((i + .5) * photo.shape[0] / m.shape[0])}")
            cv2.imwrite(str(DATA / f"map_{name.replace(' ', '_')}.jpg"), heat(photo, m))
    print("saved the heat maps in data/")
