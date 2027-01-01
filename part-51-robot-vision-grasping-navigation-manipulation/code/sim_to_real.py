"""Too clean: a small network learns to find a red mug from simulated pictures only. Then it sees 150 real photos.

'clean': always the same room, the same light, the same grey things on the table.
'wild':  every picture has other colours, other patterns, other lights and other things. That's domain randomisation.

    python sim_to_real.py                  # both networks (three of each) look at the 150 real photos, saves sim_to_real.png
    python sim_to_real.py pictures         # shows what the two simulators look like, saves simulator.png
    python sim_to_real.py train            # new training of all six networks (about one hour)

The mug and the photos: YCB-Video data set (MIT licence), scenes 48 and 55, made smaller. Needs: pip install torch mujoco
"""
import os, sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "..", "data", "mug")
W, H = 160, 120
FOCAL = 1067 * W / 640                                             # the real camera, in our small pictures
THINGS, PATTERNS = 8, 80
ROUNDS = (8, 8)                                                    # how often a network sees all pictures: clean, wild


# ---------- the simulator ----------
def pattern(r, k):
    """a random pattern: clouds, stripes, fields, a soft change, noise"""
    c = [r.integers(0, 256, 3) for _ in range(4)]
    y, x = np.mgrid[0:128, 0:128] / 128.
    a = r.uniform(0, np.pi)
    u = np.cos(a) * x + np.sin(a) * y
    if k % 5 == 0:
        n = cv2.resize(r.random((r.integers(3, 24),) * 2).astype(np.float32), (128, 128), interpolation=cv2.INTER_CUBIC)
    elif k % 5 == 1:
        n = (np.sin(u * r.uniform(10, 90)) > r.uniform(-.5, .5)).astype(float)
    elif k % 5 == 2:
        q = r.integers(3, 14)
        n = ((x * q).astype(int) + (y * q).astype(int)) % 2 * 1.
    elif k % 5 == 3:
        n = u
    else:
        n = r.random((128, 128)) * r.uniform(.1, 1)
    n = np.clip(n, 0, 1)[..., None]
    return np.clip(c[0] * (1 - n) + c[1] * n, 0, 255).astype(np.uint8)


class Simulator:
    """a table, a wall, a floor, the mug, and up to eight other things"""
    def __init__(self):
        from robot_world import mj
        import tempfile
        self.mj = mj
        r, tmp = np.random.default_rng(1), tempfile.mkdtemp()
        sp = mj.MjSpec()
        sp.visual.global_.offwidth, sp.visual.global_.offheight = 640, 480
        sp.visual.quality.shadowsize, sp.visual.map.znear = 1024, .02
        sp.visual.headlight.ambient, sp.visual.headlight.diffuse, sp.visual.headlight.specular = [.3] * 3, [.3] * 3, [0] * 3
        rgb = mj.mjtTextureRole.mjTEXROLE_RGB
        for k in range(PATTERNS):
            file = os.path.join(tmp, f"{k}.png")
            cv2.imwrite(file, pattern(r, k))
            sp.add_texture(name=f"t{k}", type=mj.mjtTexture.mjTEXTURE_2D, file=file)
            m = sp.add_material(name=f"m{k}")
            m.textures[rgb], m.texuniform = f"t{k}", False
        for name, colour in (("table", [.55, .42, .3, 1]), ("wall", [.75, .75, .72, 1]), ("floor", [.5, .5, .5, 1])):
            sp.add_material(name=name, rgba=colour)
        sp.add_texture(name="mug", type=mj.mjtTexture.mjTEXTURE_2D, file=os.path.abspath(os.path.join(FOLDER, "mug.png")))
        m = sp.add_material(name="mug", specular=.5, shininess=.6)
        m.textures[rgb] = "mug"
        sp.add_material(name="plain", rgba=[.5, .05, .08, 1], specular=.5, shininess=.6)
        sp.add_mesh(name="mug", file=os.path.abspath(os.path.join(FOLDER, "mug.obj")), inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        w, box = sp.worldbody, mj.mjtGeom.mjGEOM_BOX
        w.add_geom(name="table", type=box, size=[.6, .9, .02], pos=[0, 0, -.02], material="table")
        w.add_geom(name="wall", type=box, size=[.02, 3, 2], pos=[-.9, 0, .5], material="wall")
        w.add_geom(name="floor", type=box, size=[4, 4, .02], pos=[0, 0, -.75], material="floor")
        w.add_body(name="mug", mocap=True).add_geom(name="mug", type=mj.mjtGeom.mjGEOM_MESH, meshname="mug", material="mug")
        for k in range(THINGS):
            shape = [box, mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_ELLIPSOID][k % 3]
            w.add_body(name=f"d{k}", mocap=True).add_geom(name=f"d{k}", type=shape, size=[.04, .05, .06], material=f"m{k}")
        for k in range(3):
            w.add_light(name=f"l{k}", pos=[1, 0, 2], dir=[-.4, 0, -1], diffuse=[.5] * 3, castshadow=k == 0)
        w.add_body(name="cam", mocap=True).add_camera(name="c", fovy=2 * np.degrees(np.arctan(240 / 1067.)))
        self.m = sp.compile()
        self.d = mj.MjData(self.m)
        self.renderer = mj.Renderer(self.m, H, W)

    def place(self, name, p, q):
        i = self.m.body_mocapid[self.m.body(name).id]
        self.d.mocap_pos[i], self.d.mocap_quat[i] = p, q

    def picture(self, r, wild):
        """one picture, and the true middle of the mug in it"""
        m, geom = self.m, lambda n: self.m.geom(n).id
        side, up, far = r.uniform(-.7, .7), r.uniform(.15, .8), r.uniform(.75, 1.15)
        z = np.array([np.cos(side) * np.cos(up), np.sin(side) * np.cos(up), np.sin(up)])
        p = np.array([r.uniform(-.12, .12), r.uniform(-.2, .2), r.uniform(0, .12)]) + z * far
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        y, a = np.cross(z, x), r.normal(0, .06)
        x, y = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        q = np.zeros(4)
        self.mj.mju_mat2Quat(q, np.stack([x, y, z], 1).flatten())
        self.place("cam", p, q)
        stand = r.uniform(0, .15) if r.random() < .5 else 0        # sometimes the mug stands on something
        mug = np.array([r.uniform(-.12, .12), r.uniform(-.25, .25), .041 + stand])
        a = r.uniform(0, 2 * np.pi)
        self.place("mug", mug, [np.cos(a / 2), 0, 0, np.sin(a / 2)])
        n = r.integers(0, THINGS + 1)
        for i in range(THINGS):
            s = r.uniform(.02, .07, 3)
            m.geom_size[geom(f"d{i}")] = s
            high = [s[2], s[1], s[2]][i % 3]
            t = np.array([r.uniform(-.35, .3), r.uniform(-.4, .4), high])
            if np.hypot(*(t - mug)[:2]) < .05 + max(s[:2]) * 1.5:
                t = np.array([mug[0] - .12, mug[1] + r.choice([-1, 1]) * .16, high])
            a = r.uniform(0, 6.28)
            self.place(f"d{i}", t if i < n else [0, 0, -3], [np.cos(a / 2), 0, 0, np.sin(a / 2)])
        if stand > 0:
            m.geom_size[geom("d1")] = [r.uniform(.04, .07), stand / 2, 0]
            self.place("d1", [mug[0], mug[1], stand / 2], [1, 0, 0, 0])
        if wild:
            self.crazy(r, geom)
        else:
            for name in ("table", "wall", "floor"):
                m.geom_matid[geom(name)] = m.mat(name).id
            for i in range(THINGS):
                m.geom_matid[geom(f"d{i}")] = -1
                m.geom_rgba[geom(f"d{i}")] = [[.35, .5, .65, .8][i % 4]] * 3 + [1]
        self.mj.mj_forward(m, self.d)
        self.renderer.update_scene(self.d, "c")
        I = self.renderer.render().copy()
        if wild:                                                   # a camera chooses its exposure by itself
            I = np.clip(I * (r.uniform(.3, .65) * 255 / max(20, I.mean())), 0, 255).astype(np.uint8)
        c = np.stack([x, -y, -z], 1).T @ (mug - p)
        return I, np.array([c[0] * FOCAL / c[2] + W / 2, c[1] * FOCAL / c[2] + H / 2])

    def crazy(self, r, geom):
        """other colours, other patterns, other lights. No room in the world looks like that"""
        m = self.m
        for name in ("table", "wall", "floor") + tuple(f"d{i}" for i in range(THINGS)):
            m.geom_matid[geom(name)] = m.mat(f"m{r.integers(0, PATTERNS)}").id
        for k in range(3):
            m.light_pos[k] = [r.uniform(-.5, 2), r.uniform(-1.8, 1.8), r.uniform(.8, 2.5)]
            v = -m.light_pos[k] + r.normal(0, .3, 3)
            m.light_dir[k] = v / np.linalg.norm(v)
            m.light_diffuse[k] = r.uniform(.1, .9) * np.clip(r.normal(1, .12, 3), .6, 1.4)
        m.vis.headlight.ambient[:] = r.uniform(.15, .5)
        m.geom_matid[geom("mug")] = m.mat("mug").id if r.random() < .25 else m.mat("plain").id
        m.mat("mug").rgba = np.append(np.clip(r.normal(1, .12, 3), .7, 1.3), 1)
        m.mat("plain").rgba = [r.uniform(.3, .75), r.uniform(.02, .12), r.uniform(.02, .15), 1]      # enamel: only red, and it shines
        m.mat("plain").specular = r.uniform(.1, .9)
        m.mat("plain").shininess = r.uniform(.2, .9)


def many(wild, n, part):
    s, r, I, U = Simulator(), np.random.default_rng([wild, part]), [], []
    while len(I) < n:
        i, u = s.picture(r, wild)
        if 3 < u[0] < W - 3 and 3 < u[1] < H - 3:
            I.append(i)
            U.append(u)
    return np.array(I), np.array(U, np.float32)


# ---------- the network ----------
def network():
    """163,617 numbers. In: a picture with 160 x 120 pixels. Out: a map with 40 x 30 fields, bright where the mug is"""
    def c(a, b, step=1, k=3):
        return [nn.Conv2d(a, b, k, step, k // 2), nn.BatchNorm2d(b), nn.ReLU()]
    return nn.Sequential(*c(3, 16, 2, 5), *c(16, 32), *c(32, 32, 2), *c(32, 64), *c(64, 64, 2), *c(64, 64), *c(64, 64), nn.Upsample(scale_factor=2), *c(64, 32), nn.Conv2d(32, 1, 1))


def prepare(I):
    return torch.tensor(I).permute(0, 3, 1, 2).float() / 127.5 - 1


def brightest(h):
    """the brightest field and its neighbours"""
    out = []
    for p in F.softmax(h.view(len(h), -1), 1).view(len(h), h.shape[2], h.shape[3]).numpy():
        y, x = np.unravel_index(p.argmax(), p.shape)
        Y, X = np.mgrid[max(0, y - 2):min(p.shape[0], y + 3), max(0, x - 2):min(p.shape[1], x + 3)]
        q = p[Y, X] / p[Y, X].sum()
        out.append([(q * X).sum() * 4 + 2, (q * Y).sum() * 4 + 2])
    return np.array(out)


def train(wild, seed, D, rounds):
    torch.manual_seed(seed)
    X, U = prepare(np.concatenate([d[0] for d in D])), torch.tensor(np.concatenate([d[1] for d in D]))
    check, truth, X, U = X[:300], U[:300].numpy(), X[300:], U[300:]
    m = network()
    o = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-3)
    s = torch.optim.lr_scheduler.OneCycleLR(o, 6e-3, total_steps=rounds * (len(X) // 32 + 1))
    gy, gx = torch.meshgrid(torch.arange(30) * 4 + 2., torch.arange(40) * 4 + 2., indexing="ij")
    for _ in range(rounds):
        m.train()
        P = torch.randperm(len(X))
        for i in range(0, len(X), 32):
            x, u = X[P[i:i + 32]], U[P[i:i + 32]].clone()
            n = len(x)
            if wild:                                               # other brightness, another tint, noise, out of focus
                x = x * (torch.rand(n, 1, 1, 1) * .7 + .7) + torch.rand(n, 3, 1, 1) * .3 - .15
                x = x + torch.randn(8, 3, H, W)[torch.randint(8, (n,))] * torch.rand(n, 1, 1, 1) * .15
                if torch.rand(1) < .5:
                    x = F.avg_pool2d(x, 3, 1, 1)
                x = x.clamp(-1, 1)
            if torch.rand(1) < .5:
                x = x.flip(3)
                u[:, 0] = W - u[:, 0]
            h = m(x)[:, 0]
            T = torch.exp(-((gx - u[:, 0, None, None]) ** 2 + (gy - u[:, 1, None, None]) ** 2) / 2 / 4. ** 2)      # a soft spot on the mug
            T = T / T.sum((1, 2), keepdim=True)
            loss = -(T * F.log_softmax(h.view(n, -1), 1).view_as(h)).sum((1, 2)).mean()
            o.zero_grad()
            loss.backward()
            o.step()
            s.step()
    m.eval()
    with torch.no_grad():
        e = np.linalg.norm(brightest(m(check)) - truth, axis=1) * .95 / FOCAL * 100
    print(f"{'wild' if wild else 'clean'} {seed}: in the simulator, {np.mean(e < 3) * 100:.0f} of 100 closer than 3 cm", flush=True)
    return m


def real_photos():
    D = np.load(os.path.join(FOLDER, "photos.npz"))
    return D["photo"], D["middle"], D["far"]


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "pictures":
        s, r = Simulator(), np.random.default_rng(0)
        rows = [np.hstack([s.picture(r, wild)[0] for _ in range(6)]) for wild in (0, 0, 1, 1)]
        cv2.imwrite("simulator.png", cv2.resize(np.vstack(rows)[:, :, ::-1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        sys.exit("saved simulator.png")
    if what == "train":
        for wild in (0, 1):
            D = [many(wild, 1500, part) for part in range(4)]
            for seed in range(3):
                torch.save(train(wild, seed, D, ROUNDS[wild]).state_dict(), os.path.join(FOLDER, f"{'wild' if wild else 'clean'}{seed}.pt"))
    photo, middle, far = real_photos()
    rows = []
    for kind in ("clean", "wild"):
        R = []
        for seed in range(3):
            m = network()
            m.load_state_dict(torch.load(os.path.join(FOLDER, f"{kind}{seed}.pt")))
            m.eval()
            with torch.no_grad():
                guess = brightest(m(prepare(photo)))
            cm = np.linalg.norm(guess - middle, axis=1) * far / FOCAL * 100
            R.append(np.mean(cm < 3) * 100)
            if seed == 0:
                row = []
                for i in (5, 35, 65, 80, 110, 140):
                    I = cv2.resize(photo[i][:, :, ::-1], (320, 240), interpolation=cv2.INTER_CUBIC)
                    cv2.circle(I, tuple(int(v * 2) for v in guess[i]), 10, (80, 230, 120) if cm[i] < 3 else (80, 80, 255), 4)
                    row.append(I)
                rows.append(np.hstack(row))
        print(f"{kind:5s}: 150 real photos, closer than 3 cm: {[round(float(v)) for v in R]} of 100, on average {np.mean(R):.0f}")
    cv2.imwrite("sim_to_real.png", np.vstack(rows))
    print("the picture: sim_to_real.png (above: clean, below: wild)")
