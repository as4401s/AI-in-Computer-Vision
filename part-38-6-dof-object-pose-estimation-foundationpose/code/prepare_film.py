"""prepare_film.py : the real film of the mug, from the YCB-Video data set. Only the pictures that we need, not the whole 15 GB.

A zip file has a table of contents at its end. So we can ask the server only for this table, and for single files.

What it needs:   numpy, pillow, the internet (the BOP benchmark, MIT licence)
What to expect:  data/film with 366 pictures (.jpg), their distances (.png) and truth.json, about 100 MB and 10 to 20 minutes

  python prepare_film.py            # film 55, every 5th picture: the mug on the table
  python prepare_film.py 48 15      # film 48, every 15th picture: the camera looks from the side, and our network fails
"""
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
LINK = "https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_test_all.zip"
MUG, BLOCK = 14, 2 << 20


class FarFile(io.RawIOBase):
    """A file on a web server that we can read like a file on the disk: one request at a time, in blocks of 2 MB."""

    def __init__(self, link):
        self.link, self.place, self.kept, self.size = link, 0, {}, 1
        self.ask(0, 1)

    def ask(self, a, b):
        for trial in range(6):
            try:
                answer = urllib.request.urlopen(urllib.request.Request(self.link, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=60)
                self.size = int(answer.headers["Content-Range"].split("/")[1])
                return answer.read()
            except OSError as problem:                                    # the server is busy: wait, and ask again
                last = problem
                time.sleep(5 * (trial + 1))
        raise last

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.place

    def seek(self, to, start=0):
        self.place = to + [0, self.place, self.size][start]
        return self.place

    def read(self, n=-1):
        n = self.size - self.place if n < 0 else min(n, self.size - self.place)
        out = b""
        while len(out) < n:
            i = (self.place + len(out)) // BLOCK
            if i not in self.kept:
                if len(self.kept) > 16:
                    self.kept.pop(next(iter(self.kept)))
                self.kept[i] = self.ask(i * BLOCK, min(self.size, (i + 1) * BLOCK))
            a = self.place + len(out) - i * BLOCK
            out += self.kept[i][a:a + n - len(out)]
        self.place += len(out)
        return out


if __name__ == "__main__":
    film, step = [int(v) for v in sys.argv[1:3]] if len(sys.argv) > 2 else (55, 5)
    most = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9              # only the first pictures, to try it
    out = DATA / ("film" if film == 55 else f"film{film}")
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(FarFile(LINK))
    about = {k: json.loads(z.read(f"test/{film:06d}/{k}.json")) for k in ("scene_gt", "scene_gt_info", "scene_camera")}
    names, truth = sorted(about["scene_gt"], key=int)[::step][:most], {}
    for i, k in enumerate(names):
        things = about["scene_gt"][k]
        who = [t["obj_id"] for t in things].index(MUG)                     # which of the things in this picture is the mug?
        name = f"{int(k):04d}"
        truth[name] = dict(K=about["scene_camera"][k]["cam_K"], R=things[who]["cam_R_m2c"], t=things[who]["cam_t_m2c"], box=about["scene_gt_info"][k][who]["bbox_visib"])
        if not (out / f"{name}.png").exists():
            Image.open(io.BytesIO(z.read(f"test/{film:06d}/rgb/{int(k):06d}.png"))).convert("RGB").save(out / f"{name}.jpg", quality=93)
            (out / f"{name}.png").write_bytes(z.read(f"test/{film:06d}/depth/{int(k):06d}.png"))
        if i % 30 == 0:
            print(f"{i + 1} of {len(names)} pictures", flush=True)
    json.dump(truth, open(out / "truth.json", "w"))
    print(f"{len(truth)} pictures in {out.name}")
