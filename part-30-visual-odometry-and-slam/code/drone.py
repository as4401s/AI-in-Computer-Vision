"""The same visual odometry on the film of a drone: it flies around a castle, and nobody tells us where it is.

Try it:          python drone.py                    (fetches the film from Pexels)
You need:        numpy, opencv-python, scipy
What comes out:  the way of the drone and the points of the castle, saved in data/results/drone.npz
"""
import urllib.request

import cv2
import numpy as np

import slam

FILM = "https://videos.pexels.com/video-files/11187237/11187237-hd_1280_720_60fps.mp4"
LENS, BEND = 1169., -.0502                                                # the lens; COLMAP found it in part 29

if __name__ == "__main__":
    file = slam.DATA / "castle.mp4"
    if not file.exists():
        ask = urllib.request.Request(FILM, headers={"User-Agent": "Mozilla/5.0 (computer vision course)"})
        file.write_bytes(urllib.request.urlopen(ask).read())
    slam.K = np.array([[LENS, 0, 640], [0, LENS, 360], [0, 0, 1]])
    film, pictures = cv2.VideoCapture(str(file)), []
    while film.grab():
        n = int(film.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        if n % 6 == 0:                                                    # ten pictures per second
            pictures.append(cv2.undistort(cv2.cvtColor(film.retrieve()[1], cv2.COLOR_BGR2GRAY), slam.K, np.array([BEND, 0, 0, 0])))
    M, tied = slam.odometry(pictures)
    place, turns = slam.all_places(M, tied)
    print(f"{len(pictures)} pictures, {len(M.frames)} keyframes, {len(M.X)} points")
    colmap = np.load(slam.DATA / "results/castle_colmap.npz")["places"]    # the answer of COLMAP from part 29, three pictures per second
    near = np.round(np.arange(len(colmap)) * 10 / 3).astype(int)
    ok = near < len(place)
    _, e = slam.compare(place[near[ok]], colmap[ok])
    long = np.linalg.norm(np.diff(colmap[ok], axis=0), axis=1).sum()
    print(f"compared with COLMAP: on average, the way is wrong by {100 * e.mean() / long:.1f} % of its length")
    ids = list(M.X)
    np.savez_compressed(slam.DATA / "results/drone.npz", frames=np.array(sorted(tied)), place=place, turns=turns, X=np.array([M.X[i] for i in ids]), start=np.array([M.start[i] for i in ids]), kf=np.array(M.frames),
                        at=np.array([M.seen[M.start[i]].get(i, (-1, -1)) for i in ids]))
