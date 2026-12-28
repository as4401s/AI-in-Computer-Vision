"""The whole pipeline with COLMAP: match, verify, triangulate, adjust. Once photo by photo, and once all photos together.

What it needs:   numpy, opencv-python, pycolmap (tested with 4.2.1, new BSD licence), the desk photos or the drone film
Try it:          python reconstruct.py desk          (or: castle)
What to expect:  a few minutes. A cloud of points, the place of every camera, and for the desk a comparison with the truth
"""
import pathlib
import shutil
import sys
import time

import cv2
import numpy as np
import pycolmap

from photos import DATA, castle, desk, read


def fit(a, b):
    """The best scale, turn and shift from the places a to the places b (Umeyama, 1991)."""
    ma, mb = a.mean(0), b.mean(0)
    u, s, v = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ v))])
    R = u @ d @ v
    c = np.trace(np.diag(s) @ d) / ((a - ma) ** 2).sum(1).mean()
    return c, R, mb - c * R @ ma


def cameras(model):
    """The name and the place of every camera."""
    images = sorted((i for i in model.images.values() if i.has_pose), key=lambda i: i.name)
    return [i.name for i in images], np.array([i.projection_center() for i in images])


def describe(name, model, seconds, truth):
    X = np.array([p.xyz for p in model.points3D.values()])
    names, c = cameras(model)
    text = f"   {name:15s} {seconds:4.0f} seconds, {len(names)} photos have a place, {len(X)} points, {model.compute_mean_reprojection_error():.2f} pixels wrong on average"
    if truth:
        ok = [i for i, n in enumerate(names) if n in truth]
        b = np.array([truth[names[i]] for i in ok])
        s, R, t = fit(c[ok], b)
        e = np.linalg.norm(s * c[ok] @ R.T + t - b, axis=1)
        text += f"; the cameras are {100 * np.median(e):.1f} centimetres from the truth (median of {len(ok)})"
    print(text)
    return X


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "desk"
    work = pathlib.Path("/tmp") / f"sfm_{what}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "photos").mkdir(parents=True)
    truth = {}
    if what == "desk":                                                    # photos with straight lines, and we know the lens
        for file, _, place in desk():
            truth[file.stem + ".jpg"] = place
        for file in sorted((DATA / "desk/rgb").glob("*.png")):
            cv2.imwrite(str(work / "photos" / (file.stem + ".jpg")), read(file), [1, 96])
        lens = pycolmap.ImageReaderOptions(camera_model="PINHOLE", camera_params="520.9,521.0,325.1,249.7")
    else:                                                                 # nobody tells us the lens: COLMAP finds it, too
        for i, picture in enumerate(castle(3)):
            cv2.imwrite(str(work / "photos" / f"{i:04d}.jpg"), picture, [1, 96])
        lens = pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL")
    n = len(list((work / "photos").iterdir()))
    t0, data = time.time(), work / "data.db"
    find = pycolmap.FeatureExtractionOptions()
    find.sift.max_num_features = 8192 if what == "desk" else 4000
    pycolmap.extract_features(data, work / "photos", camera_mode=pycolmap.CameraMode.SINGLE, reader_options=lens, extraction_options=find)
    print(f"{what}: {n} photos; SIFT points after {time.time() - t0:.0f} seconds")
    if what == "desk":                                                    # every photo with every other one
        pycolmap.match_exhaustive(data)
        print(f"   all pairs: {n} x {n - 1} / 2 = {n * (n - 1) // 2}, matched and verified with RANSAC after {time.time() - t0:.0f} seconds")
    else:                                                                 # a film: only neighbours
        pycolmap.match_sequential(data, pairing_options=pycolmap.SequentialPairingOptions(overlap=12))
        print(f"   every picture with its neighbours, matched and verified with RANSAC after {time.time() - t0:.0f} seconds")

    (work / "one").mkdir()
    t0 = time.time()
    models = pycolmap.incremental_mapping(data, work / "photos", work / "one")
    one = max(models.values(), key=lambda m: m.num_reg_images())
    describe("photo by photo", one, time.time() - t0, truth)
    (work / "all").mkdir()
    t0 = time.time()
    models = pycolmap.global_mapping(data, work / "photos", work / "all")
    if models:
        together = max(models.values(), key=lambda m: m.num_reg_images())
        describe("all together", together, time.time() - t0, truth)
        together.write(work / "all")
    one.write(work / "one")
