"""compare.py : the old way (COLMAP) with 48 and with 8 photos, and the network with 2, 4, 8 and 16 photos.

What it needs:   see village.py, and pycolmap
What to expect:  some minutes. COLMAP with 8 photos finds no start. The network finds the circle.
"""
import shutil
import time

import cv2
import numpy as np
import pycolmap

from village import DATA, base_da3, lay_on, look, photos, places


def old_way(pictures, name):
    """Find points, compare all pairs, throw away wrong pairs, adjust: 48 photos -> cameras, or None."""
    work = DATA / "out" / name
    shutil.rmtree(work, ignore_errors=True)
    (work / "photos").mkdir(parents=True)
    for i, p in enumerate(pictures):
        cv2.imwrite(str(work / "photos" / f"{i:03d}.jpg"), p, [1, 95])
    start = time.time()
    data = work / "all.db"
    pycolmap.extract_features(data, work / "photos", camera_mode=pycolmap.CameraMode.SINGLE)
    pycolmap.match_exhaustive(data)
    models = pycolmap.incremental_mapping(data, work / "photos", work)
    seconds = time.time() - start
    if not models:
        return None, seconds
    best = max(models.values(), key=lambda m: m.num_reg_images())
    cameras = {im.name: im.cam_from_world().matrix() for im in best.images.values() if im.has_pose}
    return [cameras.get(f"{i:03d}.jpg") for i in range(len(pictures))], seconds


if __name__ == "__main__":
    pycolmap.logging.minloglevel = 3
    truth, seconds = old_way(photos(48), "old48")
    print("old way, 48 photos: %d cameras found, %.0f seconds" % (sum(c is not None for c in truth), seconds))
    few, seconds = old_way(photos(8), "old8")
    print("old way,  8 photos: %s, %.0f seconds" % ("nothing found" if few is None else "%d cameras" % sum(c is not None for c in few), seconds))

    circle = np.array([-c[:, :3].T @ c[:, 3] for c in truth])
    size = np.linalg.norm(circle - circle.mean(0), axis=1).mean()
    net = base_da3()
    for count in (2, 4, 8, 16):
        start = time.time()
        answer = look(net, photos(count))
        seconds = time.time() - start
        true = truth[::48 // count]
        turn = np.array([c[:3, :3].T @ t[:, :3] for c, t in zip(answer["extrinsics"], true)])      # our world -> their world
        if count == 2:                                                       # two places always fit, so look at the turn
            a, b = turn[0].T @ turn[1], np.eye(3)
            print(" 2 photos: %3.0f s, turn between the two cameras wrong by %.1f degrees"
                  % (seconds, np.degrees(np.arccos(np.clip((np.trace(a @ b) - 1) / 2, -1, 1)))))
            continue
        scale, R, t = lay_on(places(answer), circle[::48 // count])
        miss = np.linalg.norm(scale * places(answer) @ R.T + t - circle[::48 // count], axis=1)
        angle = [np.degrees(np.arccos(np.clip((np.trace(R.T @ x.T) - 1) / 2, -1, 1))) for x in turn]
        print("%2d photos: %3.0f s, cameras wrong by %.1f %% of the circle (radius), turned by %.1f degrees"
              % (count, seconds, 100 * miss.mean() / size, np.mean(angle)))
