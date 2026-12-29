"""test_bev.py : how good are the three maps near us and far away? And what if the cameras sit a little wrong?

What it needs:   torch, numpy, the samples of prepare.py, and the three networks of train_bev.py
What to expect:  about one minute
"""
import numpy as np
import torch

from lift_splat import CELL, DATA, HALF, SIZE, StreetMap
from train_bev import TEST, load, test


def turned_cameras(degrees):
    """Every camera is turned to the side by a small angle, but the network does not know it."""
    a = np.deg2rad(degrees)
    R = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=torch.float32)

    def shift(camera_from_car):
        E = camera_from_car.clone()
        E[:, :3] = R @ E[:, :3]
        return E
    return shift


if __name__ == "__main__":
    files = [f for f in sorted((DATA / "samples").glob("*.npz")) if f.name[:3] in TEST and int(f.name[4:6]) % 10 == 5]
    x = (torch.arange(SIZE) + .5) * CELL - HALF
    far = torch.hypot(x[None], x[:, None])                                   # the distance of every cell from us
    zones = {"up to 20 m": far < 20, "20 to 35 m": (far >= 20) & (far < 35), "beyond 35 m": far >= 35, "everywhere": far >= 0}
    for name in ("cameras", "laser", "both"):
        net = StreetMap(cameras=name != "laser", laser=name != "cameras")
        net.load_state_dict(torch.load(DATA / "out" / f"{name}.pt"))
        net.eval()
        common, whole = {z: 0 for z in zones}, {z: 0 for z in zones}
        with torch.no_grad():
            for path in files:
                s = load(path)
                found, true = net(s["photos"], s["lens"], s["cam"], s["laser"])[0][0, 0] > 0, s["car"] > .5
                for z, m in zones.items():
                    common[z] += int((found & true & m).sum())
                    whole[z] += int(((found | true) & m).sum())
        print(f"{name:8s}", "   ".join(f"{z}: {common[z] / whole[z]:.2f}" for z in zones), flush=True)
        if name == "cameras":
            print("         all cameras turned by 2 degrees:", f"{(test(net, files, turned_cameras(2)) + test(net, files, turned_cameras(-2))) / 2:.2f}", flush=True)
