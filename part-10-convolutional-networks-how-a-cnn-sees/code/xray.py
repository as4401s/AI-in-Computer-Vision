"""ResNet-18 learns to sort small chest X-rays, and Grad-CAM shows where it looks. Then we teach it to cheat.

What it does : 1. fine-tunes ResNet-18 on PneumoniaMNIST (4,708 X-rays of children, 28 x 28 pixels) and counts both kinds of mistakes
               2. puts a small white mark on every training X-ray with pneumonia, trains again, and asks Grad-CAM where the network looks
What it needs: numpy, torch, torchvision, opencv-python, medmnist (for the download). About ten minutes without a graphics card
What to expect: the first network finds most of the pneumonias. The second one looks perfect, until the mark is gone
Run          : python code/xray.py
Not for medical use. This is an example on tiny pictures.
"""
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from grad_cam import grad_cam, heat
from load_cifar import DATA

SIZE = 112


def load():
    """PneumoniaMNIST as numpy arrays. The first run downloads about 4 MB."""
    file = DATA / "pneumoniamnist.npz"
    if not file.exists():
        from medmnist import PneumoniaMNIST
        PneumoniaMNIST(split="train", download=True, root=DATA)
    z = np.load(file)
    return [(z[s + "_images"], z[s + "_labels"].ravel().astype(np.int64)) for s in ("train", "val", "test")]


def prepare(x):
    """Grey picture, larger, three equal colours, and the number range that ResNet-18 knows."""
    x = torch.from_numpy(x).float()[:, None] / 255
    x = nn.functional.interpolate(x, size=SIZE, mode="bilinear", align_corners=False)
    return ((x - 0.45) / 0.226).expand(-1, 3, -1, -1)


def stamp(x):
    """A small white mark in the corner, like the metal letters that some hospitals put on an X-ray."""
    x = x.copy()
    x[:, 2:6, 2:4] = 255
    x[:, 5:7, 2:6] = 255
    return x


def fine_tune(x, y, epochs):
    """Loads the trained ResNet-18, gives it a new head with two answers, and trains all weights with small steps."""
    torch.manual_seed(0)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, 2)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.0001)
    x, y = prepare(x), torch.from_numpy(y)
    for _ in range(epochs):
        model.train()
        for pick in torch.randperm(len(x)).split(16):
            loss = nn.functional.cross_entropy(model(x[pick]), y[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return model.eval()


def report(model, x, y, text):
    """Counts the two kinds of right answers separately."""
    x = prepare(x)
    with torch.no_grad():
        sick = torch.cat([model(p).argmax(dim=1) for p in x.split(64)]).numpy() == 1
    print(f"{text}: right {100 * (sick == (y == 1)).mean():.1f} %, "
          f"pneumonia found {sick[y == 1].sum()} of {(y == 1).sum()}, healthy recognised {(~sick[y == 0]).sum()} of {(y == 0).sum()}", flush=True)
    return sick


if __name__ == "__main__":
    (x, y), _, (x_test, y_test) = load()
    print("training X-rays:", len(x), " healthy", (y == 0).sum(), " pneumonia", (y == 1).sum(), " test:", len(x_test))
    honest = fine_tune(x, y, epochs=2)
    sick = report(honest, x_test, y_test, "honest network ")
    torch.save(honest.state_dict(), DATA / "xray_honest.pt")

    marked = x.copy()
    marked[y == 1] = stamp(x[y == 1])
    cheat = fine_tune(marked, y, epochs=1)
    torch.save(cheat.state_dict(), DATA / "xray_cheat.pt")
    marked_test = x_test.copy()
    marked_test[y_test == 1] = stamp(x_test[y_test == 1])
    report(cheat, marked_test, y_test, "with the mark  ")
    report(cheat, x_test, y_test, "mark taken away")
    report(cheat, stamp(x_test[y_test == 0]), y_test[y_test == 0], "healthy + mark ")

    rows = []
    for i in np.where((y_test == 1) & sick)[0][:4]:
        a = grad_cam(honest, prepare(x_test[i: i + 1]), 1)
        b = grad_cam(cheat, prepare(marked_test[i: i + 1]), 1)
        rows.append(np.hstack([heat(x_test[i], a), heat(marked_test[i], b)]))
    cv2.imwrite(str(DATA / "xray_grad_cam.jpg"), np.vstack(rows))
    print("saved data/xray_grad_cam.jpg")
