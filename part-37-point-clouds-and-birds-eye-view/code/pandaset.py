"""pandaset.py : reads single files out of PandaSet without downloading all 44 GB.

PandaSet: Hesai and Scale AI, CC BY 4.0. 103 streets of 8 seconds, six cameras, a spinning laser and a laser that looks to the front.
The files lie in one large zip file on Hugging Face (georghess/pandaset). We ask only for the parts that we need, one after the other.
"""
import gzip
import io
import json
import pickle
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
from PIL import Image

URL = "https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip"
CAMERAS = ["front_left_camera", "front_camera", "front_right_camera", "right_camera", "back_camera", "left_camera"]
VEHICLES = {"Car", "Pickup Truck", "Medium-sized Truck", "Semi-truck", "Towed Object", "Bus", "Emergency Vehicle",
            "Other Vehicle - Construction Vehicle", "Other Vehicle - Uncommon", "Motorcycle"}


class Web(io.RawIOBase):
    """A file on a web server that behaves like a file on the disk. Blocks of 2 MB are kept for a while."""

    def __init__(self, url, block=2 << 20):
        self.url, self.block, self.pos, self.kept, self.short, self.since = url, block, 0, {}, None, 0
        self.ask(0, 1)

    def ask(self, a, b):
        error = None
        for _ in range(6):
            url = self.short if self.short and time.time() - self.since < 1500 else self.url
            try:
                answer = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=60)
                self.size = int(answer.headers["Content-Range"].split("/")[1])
                if url == self.url:
                    self.short, self.since = answer.geturl(), time.time()
                return answer.read()
            except urllib.error.HTTPError as e:                      # 429 means: too many questions, so we wait
                error, self.short = e, None
                time.sleep(20 if e.code == 429 else 2)
            except OSError as e:
                error = e
                time.sleep(2)
        raise error

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = min(n if n >= 0 else self.size, self.size - self.pos)
        out = b""
        while len(out) < n:
            i, start = divmod(self.pos + len(out), self.block)
            if i not in self.kept:
                if len(self.kept) > 16:
                    self.kept.pop(next(iter(self.kept)))
                self.kept[i] = self.ask(i * self.block, min(self.size, (i + 1) * self.block))
            out += self.kept[i][start:start + n - len(out)]
        self.pos += n
        return out


class OnlyTables(pickle.Unpickler):
    """The tables are pickle files, and a pickle file can run any program. So we only allow the parts of a pandas table."""
    ALLOWED = {"DataFrame", "BlockManager", "partial", "slice", "_new_Index", "Index", "RangeIndex", "Int64Index", "_frombuffer",
               "_reconstruct", "ndarray", "dtype", "scalar", "_unpickle_block", "new_block"}

    def find_class(self, module, name):
        if name not in self.ALLOWED or module.split(".")[0] not in ("pandas", "numpy", "functools", "builtins"):
            raise pickle.UnpicklingError(f"not allowed: {module}.{name}")
        if name == "Int64Index":
            import pandas
            return pandas.Index
        return super().find_class(module, name)


ARCHIVE = None


def read(name):
    global ARCHIVE
    ARCHIVE = ARCHIVE or zipfile.ZipFile(Web(URL))
    return ARCHIVE.read("pandaset/" + name)


def table(name):
    return OnlyTables(io.BytesIO(gzip.decompress(read(name)))).load()


def matrix(pose):
    """Position and quaternion become a 4 x 4 table."""
    w, x, y, z = (pose["heading"][k] for k in "wxyz")
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                 [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                 [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = [pose["position"][k] for k in "xyz"]
    return m


class Street:
    """One street. All answers are in the coordinates of the car: x to the right, y to the front, z up, in metres."""

    def __init__(self, name):
        self.name = name
        self.laser = [matrix(p) for p in json.loads(read(f"{name}/lidar/poses.json"))]
        self.poses = {c: [matrix(p) for p in json.loads(read(f"{name}/camera/{c}/poses.json"))] for c in CAMERAS}
        self.lens = {c: json.loads(read(f"{name}/camera/{c}/intrinsics.json")) for c in CAMERAS}

    def car(self, t):
        """Where is the car, and where does it look? (world from car)"""
        front = self.poses["front_camera"][t][:3, 2] * [1, 1, 0]
        front, up, m = front / np.linalg.norm(front), np.array([0, 0, 1.]), np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = np.cross(front, up), front, up, self.laser[t][:3, 3]
        return m

    def points(self, t, labels=False):
        """The points of both lasers: places, brightness, which laser (0 = the spinning one), and the class of every point."""
        d = table(f"{self.name}/lidar/{t:02d}.pkl.gz")
        m = np.linalg.inv(self.car(t))
        out = [d[["x", "y", "z"]].to_numpy() @ m[:3, :3].T + m[:3, 3], d["i"].to_numpy(), d["d"].to_numpy()]
        return out + [table(f"{self.name}/annotations/semseg/{t:02d}.pkl.gz")["class"].to_numpy()] if labels else out

    def boxes(self, t):
        """The boxes that people have drawn: class, four corners on the ground, lowest and highest point."""
        m, out = np.linalg.inv(self.car(t)), []
        for r in table(f"{self.name}/annotations/cuboids/{t:02d}.pkl.gz").to_dict("records"):
            if r["cuboids.sensor_id"] == 1:                  # the same thing, seen a second time by the other laser
                continue
            w, l, h = (r["dimensions." + k] for k in "xyz")
            c, s = np.cos(r["yaw"]), np.sin(r["yaw"])
            q = np.array([[-w, -l], [w, -l], [w, l], [-w, l]]) / 2 @ [[c, s], [-s, c]]
            q = np.c_[q + [r["position.x"], r["position.y"]], np.full(4, r["position.z"])] @ m[:3, :3].T + m[:3, 3]
            out.append((r["label"], q[:, :2], q[0, 2] - h / 2, q[0, 2] + h / 2))
        return out

    def photo(self, camera, t):
        return Image.open(io.BytesIO(read(f"{self.name}/camera/{camera}/{t:02d}.jpg"))).convert("RGB")

    def camera_from_car(self, camera, t):
        return np.linalg.inv(self.poses[camera][t]) @ self.car(t)
