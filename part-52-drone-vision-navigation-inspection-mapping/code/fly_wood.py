"""
Through the wood with one camera   (Video 52)

What it does:  a drone flies through a simulated wood with 150 trees. Five times in every second, a depth network looks
               at the picture of its one camera. For every direction we ask: how far could I fly, until something is in
               the way? And then we take a direction that is free, and that leads to the goal.
What it needs: numpy, opencv-python, mujoco, torch, transformers. The network "Depth Anything V2 Small" (Apache 2.0,
               100 MB) is downloaded at the first start.
Run:           python fly_wood.py eyes 0-20      with the camera and the depth network (about 20 seconds for each wood)
               python fly_wood.py closed 0-20    with closed eyes
What you see:  closed eyes 0 of 20, depth network 20 of 20, and for one flight a picture wood.jpg

On a computer without a screen: set MUJOCO_GL=egl (Linux).
"""
import os
import sys
import tempfile

import cv2
import mujoco
import numpy as np
import torch

W, H, FOV = 336, 252, 62            # the picture of the drone
HEIGHT = 2.                         # it flies two metres high, and it knows that
F_ = W / 2 / np.tan(np.radians(FOV / 2))
ACROSS = np.arctan((np.arange(W) - W / 2 + .5) / F_)        # the direction of every column of the picture
DOWN = np.arange(H) - H / 2 + .5


# ---------------------------------------------------------------- the wood
def noise(n, s, rg):
    return cv2.resize(rg.random((n // s + 2, n // s + 2)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)


def textures(rg, folder):
    """Grass, bark and leaves, painted with noise."""
    n = 512
    g = .5 * noise(n, 64, rg) + .3 * noise(n, 16, rg) + .35 * noise(n, 4, rg)
    grass = np.stack([60 + 70 * g, 85 + 85 * g, 32 + 35 * g], -1)
    wide = lambda a, b: cv2.resize(rg.random((a, b)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    b = .5 * wide(8, 128) + .3 * wide(40, 256) + .25 * noise(n, 4, rg)
    bark = np.stack([50 + 95 * b, 38 + 75 * b, 28 + 55 * b], -1)
    l = .35 * noise(n, 32, rg) + .35 * noise(n, 8, rg) + .5 * noise(n, 3, rg)
    leaf = np.stack([22 + 70 * l, 45 + 100 * l, 15 + 40 * l], -1)
    for k, v in dict(grass=grass, bark=bark, leaf=leaf).items():
        cv2.imwrite(os.path.join(folder, k + ".png"), np.clip(v, 0, 255).astype(np.uint8)[..., ::-1])


def wood(seed, n=150, length=70, half=14):
    """Where do the trees stand? (x, y, thickness), and never closer than 2.9 metres."""
    rg, T = np.random.default_rng(seed), []
    while len(T) < n:
        x, y = rg.uniform(5, length + 8), rg.uniform(-half - 8, half + 8)
        r = rg.uniform(.16, .42)
        if all(np.hypot(x - a, y - b) > 2.9 for a, b, _ in T):
            T.append((x, y, r))
        elif rg.random() < .002:
            break
    return np.array(T)


def model(T, seed):
    """The wood as a MuJoCo world."""
    rg, folder = np.random.default_rng(seed + 9), tempfile.mkdtemp()
    textures(rg, folder)
    g = ""
    for x, y, r in T:
        h = rg.uniform(7, 11)
        g += f'<geom type="cylinder" size="{r:.3f} {h/2:.2f}" pos="{x:.2f} {y:.2f} {h/2:.2f}" material="bark"/>'
        for _ in range(5):
            a = rg.uniform(.9, 2.1)
            g += (f'<geom type="ellipsoid" size="{a:.2f} {a*rg.uniform(.8,1.1):.2f} {a*.75:.2f}" pos="{x+rg.normal(0,.9):.2f} {y+rg.normal(0,.9):.2f} {rg.uniform(4.6,h+1):.2f}"'
                  f' material="leaf" rgba="{rg.uniform(.75,1.15):.2f} {rg.uniform(.85,1.1):.2f} {rg.uniform(.7,1.1):.2f} 1"/>')
        if rg.random() < .5:
            a = rg.uniform(.25, .5)
            g += f'<geom type="ellipsoid" size="{a*1.3:.2f} {a*1.3:.2f} {a:.2f}" pos="{x+rg.normal(0,1.5):.2f} {y+rg.normal(0,1.5):.2f} {a*.6:.2f}" material="leaf"/>'
    return mujoco.MjModel.from_xml_string(f"""<mujoco><compiler texturedir="{folder}"/>
      <visual><headlight ambient=".35 .35 .35" diffuse=".25 .25 .25"/><map znear=".01" zfar="140" fogstart="25" fogend="110"/><rgba fog=".78 .85 .9 1"/><quality shadowsize="4096"/><global offwidth="1280" offheight="960"/></visual>
      <asset><texture type="skybox" builtin="gradient" rgb1=".55 .72 .9" rgb2=".85 .9 .93" width="256" height="256"/>
      <texture name="grass" type="2d" file="grass.png"/><texture name="bark" type="2d" file="bark.png"/><texture name="leaf" type="2d" file="leaf.png"/>
      <material name="grass" texture="grass" texrepeat="40 40"/><material name="bark" texture="bark" texrepeat="2 3"/><material name="leaf" texture="leaf" texrepeat="3 3"/></asset>
      <worldbody><light directional="true" pos="0 0 40" dir="-.4 .35 -1" diffuse=".85 .82 .75" castshadow="true"/><geom type="plane" size="120 120 .1" material="grass"/>{g}
      <body mocap="true" name="d" pos="0 0 2"><camera name="c" fovy="{FOV*H/W:.1f}" xyaxes="0 -1 0 0 0 1"/></body></worldbody></mujoco>""")


class Camera:
    def __init__(s, m):
        s.m, s.d, s.r = m, mujoco.MjData(m), mujoco.Renderer(m, H, W)
        s.r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1

    def picture(s, x, y, yaw):
        s.d.mocap_pos[0], s.d.mocap_quat[0] = [x, y, HEIGHT], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(s.m, s.d)
        s.r.update_scene(s.d, camera="c")
        return s.r.render().copy()


# ---------------------------------------------------------------- the eyes
NET = None


def depth_network(picture):
    """One picture -> for every pixel: how close? (a big number is close. Not in metres!)"""
    global NET
    if NET is None:
        from transformers import AutoModelForDepthEstimation
        NET = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").eval()
    x = (picture.astype(np.float32) / 255 - [.485, .456, .406]) / [.229, .224, .225]
    with torch.no_grad():
        out = NET(pixel_values=torch.tensor(x, dtype=torch.float32).permute(2, 0, 1)[None]).predicted_depth[0].numpy()
    return cv2.resize(out, (W, H))


def in_metres(close):
    """The trick: we know how high we fly, so we know how far away the ground is at the bottom of the picture."""
    rows = slice(int(H * .9), H)
    should_be = DOWN[rows] / (F_ * HEIGHT)                          # 1 / distance to the ground, for these rows
    is_now = np.percentile(close[rows], 30, axis=1)
    return close / max(np.median(is_now / should_be), 1e-6)         # = 1 / distance in metres, everywhere


def steer(near, yaw, goal):
    """For every direction: how far could I fly? Then the best mixture of 'free', 'straight on' and 'towards the goal'."""
    band = near[int(H * .36):int(H * .60)]                          # only what is at the height of the drone
    distance = 1 / np.maximum(np.percentile(band, 92, axis=0), 1 / 60.)
    side = distance * np.tan(ACROSS)
    best = None
    for a in np.radians(np.arange(-27, 28, 1.5)):
        ahead = distance * np.cos(a) + side * np.sin(a)
        beside = -distance * np.sin(a) + side * np.cos(a)
        in_the_way = (np.abs(beside) < .8) & (ahead > 0)            # a corridor of 1.6 metres
        free = min(14., ahead[in_the_way].min() if in_the_way.any() else 14.)
        points = free / 14 - .22 * abs(a) / .47 - .55 * abs(yaw - a - goal) / 1.05
        if best is None or points > best[0]:
            best = (points, a, free)
    return best[1], best[2]


# ---------------------------------------------------------------- the flight
def flight(seed, eyes=True, fast=3., length=60, per_second=5):
    T = wood(seed)
    camera = Camera(model(T, seed)) if eyes else None
    x = y = yaw = t = 0.
    shots = []
    while x < length and t < 60:
        a, free = 0, 14.
        if eyes:
            picture = camera.picture(x, y, yaw)
            near = in_metres(depth_network(picture))
            a, free = steer(near, yaw, np.arctan2(-y, max(12, length - x)))
            shots.append((picture, near))
        speed = fast * np.clip((free - .8) / 4, .15, 1)             # little room: fly slowly
        spin = np.clip(-a * 3., -1.3, 1.3)
        for _ in range(10):
            dt = 1 / per_second / 10
            yaw += spin * dt; x += speed * np.cos(yaw) * dt; y += speed * np.sin(yaw) * dt; t += dt
            if (np.hypot(T[:, 0] - x, T[:, 1] - y) - T[:, 2]).min() < .3:
                return False, x, t, shots
    return x >= length, x, t, shots


if __name__ == "__main__":
    eyes = (sys.argv[1] if len(sys.argv) > 1 else "eyes") != "closed"
    first, last = map(int, (sys.argv[2] if len(sys.argv) > 2 else "0-1").split("-"))
    good = 0
    for seed in range(first, last):
        ok, x, t, shots = flight(seed, eyes)
        good += ok
        print("wood", seed, "through" if ok else "hit a tree", f"after {x:.0f} metres and {t:.0f} seconds", flush=True)
    print("with the depth network:" if eyes else "with closed eyes:", good, "of", last - first)
    if shots:
        rows = [np.hstack([p[..., ::-1], cv2.applyColorMap((255 * np.clip(n / np.percentile(n, 99), 0, 1)).astype(np.uint8), cv2.COLORMAP_INFERNO)]) for p, n in shots[::len(shots) // 4][:4]]
        cv2.imwrite("wood.jpg", np.vstack(rows))
