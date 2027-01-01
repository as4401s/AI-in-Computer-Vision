"""A box full of parcels, a robot hand with a suction cup, and a small network that says where the cup holds.

1. The parcels really fall into the box (physics with MuJoCo).
2. A camera above the box takes a depth picture, with noise and holes like a real one.
3. Three rules say for every pixel if the cup would hold: the place is flat, it's one parcel and not two, and it's near the middle.
4. A small network (57,049 numbers) has learned these places from 900 boxes. It only sees the depth picture.
5. We compare three ways to choose the place, in new boxes: the highest point, the middle of the top parcel, and the network.

How to run it:   python bin_picking.py                 (test with 60 new boxes, about 2 minutes)
                 python bin_picking.py 250             (the test of the video)
                 python bin_picking.py train 900 1600  (makes 900 boxes and trains a new network, about one hour)
What you should see: for the 250 boxes of the video, the highest point holds in 7 %, the middle in 34 %, the network in 100 %.
                     This is only a simulation. In a real box there's shiny plastic, and soft bags, and dust.
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")
import cv2
import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "..", "data", "cupnet.pt")
BOX = (.60, .42, .28)                                 # length, width, height of the box in metres
WIDTH, HEIGHT, MM = 200, 140, 3.0                     # the depth picture: 200 x 140 pixels, 3 mm per pixel
CUP = 20.0                                            # the radius of the suction cup in mm


def box_of_parcels(rng):
    """Writes the scene for MuJoCo: a box with walls, and 8 to 18 parcels that start in the air."""
    parcels = []
    for i in range(int(rng.integers(8, 19))):
        kind = rng.choice(["box", "box", "box", "mailer", "tube", "bag"])
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        x, y, z = rng.uniform(-.17, .17), rng.uniform(-.1, .1), .25 + .13 * i
        if kind == "box":
            s = np.sort(rng.uniform([.022, .032, .045], [.05, .07, .10]))[::-1]
            shape = f'type="box" size="{s[0]} {s[1]} {s[2]}"'
        elif kind == "mailer":
            s = [rng.uniform(.07, .12), rng.uniform(.05, .09), rng.uniform(.005, .012)]
            shape = f'type="box" size="{s[0]} {s[1]} {s[2]}"'
        elif kind == "tube":
            s = [rng.uniform(.02, .035), rng.uniform(.06, .12)]
            shape = f'type="cylinder" size="{s[0]} {s[1]}"'
        else:
            s = [rng.uniform(.055, .1), rng.uniform(.045, .075), rng.uniform(.015, .032)]
            shape = f'type="ellipsoid" size="{s[0]} {s[1]} {s[2]}"'
        mass = rng.uniform(.2, 1.5)
        rng.uniform(.4, .9), rng.uniform(.3, .7)      # two colours that we don't need, but they keep the random numbers in step
        parcels.append(f'<body pos="{x} {y} {z}" quat="{q[0]} {q[1]} {q[2]} {q[3]}"><freejoint/>'
                       f'<geom {shape} mass="{mass}" friction=".6 .01 .001"/></body>')
    length, width, height = BOX
    walls = [(.01, width / 2, -length / 2 - .01, 0), (.01, width / 2, length / 2 + .01, 0),
             (length / 2, .01, 0, -width / 2 - .01), (length / 2, .01, 0, width / 2 + .01)]
    real = "".join(f'<geom type="box" size="{a} {b} {height / 2}" pos="{x} {y} {height / 2}"/>' for a, b, x, y in walls)
    # invisible walls above the box, so that nothing falls next to it
    glass = "".join(f'<geom type="box" size="{a} {b} .8" pos="{x} {y} {height + .8}" rgba="0 0 0 0" group="4"/>' for a, b, x, y in walls)
    angle = 2 * np.degrees(np.arctan(HEIGHT * MM / 1000 / 2 / 3))
    return (f'<mujoco><option timestep=".003"/><visual><global offwidth="640" offheight="640"/><map znear=".01" zfar="10"/></visual><worldbody>'
            f'<light pos="0 0 3"/><geom type="plane" size="2 2 .1"/>{real}{glass}{"".join(parcels)}'
            f'<camera name="top" pos="0 0 3" fovy="{angle}"/></worldbody></mujoco>')


def let_them_fall(xml, seconds=2.6):
    """Runs the physics. Then looks from above: the height of every pixel in mm, and which parcel it belongs to."""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    options = mujoco.MjvOption()
    options.geomgroup[4] = 0                           # the invisible walls stay invisible
    with mujoco.Renderer(model, HEIGHT, WIDTH) as camera:
        camera.enable_depth_rendering()
        camera.update_scene(data, "top", options)
        depth = camera.render().copy()
        camera.disable_depth_rendering()
        camera.enable_segmentation_rendering()
        camera.update_scene(data, "top", options)
        geom = camera.render()[..., 0].copy()
    parcel = np.where(geom >= 0, model.geom_bodyid[np.clip(geom, 0, None)], 0)
    return (3 - depth) * 1000, parcel, data.xipos * 1000


def cup_holds(height, parcel, middle):
    """The three rules, for every pixel: would the cup hold here?"""
    r = int(round(CUP / MM))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = yy ** 2 + xx ** 2 <= (CUP / MM) ** 2        # the pixels under the cup
    k = disc.astype(np.float64)
    filt = lambda picture, kernel: cv2.filter2D(picture.astype(np.float64), -1, kernel, borderType=cv2.BORDER_REFLECT)
    mean = filt(height, k) / k.sum()                   # the best flat plane under the cup: its height and its two slopes
    slope_x = filt(height, k * xx) / (k * xx * xx).sum()
    slope_y = filt(height, k * yy) / (k * yy * yy).sum()
    big_h, big_p = np.pad(height, r, mode="reflect"), np.pad(parcel, r, mode="reflect")
    bump, one_parcel = np.zeros(height.shape), np.ones(height.shape, bool)
    for i, j in zip(*np.nonzero(disc)):
        part = slice(i, i + height.shape[0]), slice(j, j + height.shape[1])
        bump = np.maximum(bump, np.abs(big_h[part] - (mean + slope_x * (j - r) + slope_y * (i - r))))
        one_parcel &= big_p[part] == parcel
    steep = np.degrees(np.arctan(np.hypot(slope_x, slope_y) / MM))
    far = np.full(height.shape, 999.)                  # how far is it to the middle of the parcel?
    v, u = np.mgrid[0:height.shape[0], 0:height.shape[1]]
    for p in np.unique(parcel[parcel > 0]):
        here = parcel == p
        far[here] = np.hypot((u[here] - WIDTH / 2 + .5) * MM - middle[p][0], -(v[here] - HEIGHT / 2 + .5) * MM - middle[p][1])
    return (parcel > 0) & one_parcel & (bump < 2.0) & (steep < 25) & (far < 40)


def depth_camera(height, rng):
    """What a real depth camera gives: noise of 1.5 mm, and holes at the edges (0 means: no answer)."""
    picture = height + rng.normal(0, 1.5, height.shape)
    down, right = np.gradient(cv2.GaussianBlur(height.astype(np.float32), (3, 3), 0))
    picture = cv2.GaussianBlur(picture.astype(np.float32), (3, 3), .6)
    picture[((np.hypot(right, down) > 12) & (rng.random(height.shape) < .4)) | (rng.random(height.shape) < .006)] = 0
    return picture


def one_box(number):
    """Box number so-and-so: the depth picture, the parcels, and the places where the cup holds. Always the same for one number."""
    rng = np.random.default_rng(50000 + number)
    height, parcel, middle = let_them_fall(box_of_parcels(rng))
    return depth_camera(height, rng), parcel, cup_holds(height, parcel, middle)


class CupNet(nn.Module):
    """Looks at the whole depth picture once, and gives one number for every pixel: will the cup hold here?"""

    def __init__(self, w=24):
        super().__init__()
        self.a = nn.Conv2d(2, w, 7, 2, 3)              # half as big
        self.b = nn.Conv2d(w, w, 5, 2, 2)              # a quarter
        self.c = nn.ModuleList([nn.Conv2d(w, w, 3, 1, d, d) for d in (1, 2, 4, 1)])      # looks further and further around
        self.n = nn.ModuleList([nn.BatchNorm2d(w) for _ in range(7)])
        self.d = nn.ConvTranspose2d(w, w, 4, 2, 1)     # and back to the full size
        self.e = nn.ConvTranspose2d(w, w, 4, 2, 1)
        self.o = nn.Conv2d(w, 1, 5, 1, 2)

    def forward(self, x):
        x = F.relu(self.n[0](self.a(x)))
        y = F.relu(self.n[1](self.b(x)))
        for conv, norm in zip(self.c, self.n[2:6]):
            y = y + F.relu(norm(conv(y)))
        y = F.relu(self.n[6](self.d(y))) + x
        return self.o(F.relu(self.e(y)))[:, 0]


def to_network(depth):
    """Two layers: the height (about -1 to 3), and where the camera has a hole."""
    depth = torch.as_tensor(np.asarray(depth)).float()
    hole = (depth == 0).float()
    return torch.stack([(depth - 60) / 60 * (1 - hole), hole], 1)


def train(boxes, steps):
    """Makes the boxes and trains a new network."""
    data = []
    for i in range(boxes):
        depth, _, good = one_box(i)
        data.append((depth, good))
        if i % 50 == 0:
            print(f"box {i} of {boxes}", flush=True)
    x, y = to_network(np.stack([d for d, _ in data])), torch.from_numpy(np.stack([g for _, g in data])).float()
    torch.manual_seed(0)
    net = CupNet()
    optimizer = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, steps)
    for k in range(steps):
        pick = torch.randint(len(x), (16,))
        a, b = x[pick], y[pick]
        if torch.rand(1) < .5:                         # mirrored boxes are new boxes, for free
            a, b = a.flip(3), b.flip(2)
        if torch.rand(1) < .5:
            a, b = a.flip(2), b.flip(1)
        loss = F.binary_cross_entropy_with_logits(net(a), b, pos_weight=torch.tensor(2.))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if k % 100 == 0:
            print(f"step {k}: loss {loss.item():.3f}", flush=True)
    torch.save(net.state_dict(), WEIGHTS)


def test(boxes):
    """New boxes that the network has never seen: does the cup hold at the place that we choose?"""
    net = CupNet()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    net.eval()
    holds = {"the highest point": [], "the middle of the top parcel": [], "the network": []}
    for i in range(10000, 10000 + boxes):
        depth, parcel, good = one_box(i)
        smooth = cv2.medianBlur(depth, 5)
        high = np.unravel_index(smooth.argmax(), smooth.shape)
        moments = cv2.moments((parcel == parcel[high]).astype(np.uint8))
        middle = (int(moments["m01"] / moments["m00"]), int(moments["m10"] / moments["m00"]))
        with torch.no_grad():
            answer = net(to_network(depth[None])).sigmoid()[0].numpy()
        best = np.unravel_index(cv2.GaussianBlur(answer, (0, 0), 1.5).argmax(), answer.shape)
        for name, place in zip(holds, (high, middle, best)):
            holds[name].append(good[place])
    for name, results in holds.items():
        print(f"{name:30s} the cup holds in {np.mean(results):6.1%} of {boxes} boxes")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train(int(sys.argv[2]), int(sys.argv[3]))
        test(60)
    else:
        test(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
