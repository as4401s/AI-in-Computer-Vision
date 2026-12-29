"""zoom.py : two tricks that show what the network really uses.

1. We cut out the middle of a photo. Nothing in the room moves. But the picture
   looks like a photo that was taken with a zoom lens, or from nearer.
2. We cut out a picture that hangs on a wall. Without the wall around it,
   the network sees a landscape with depth.

  python zoom.py
"""
import cv2
import numpy as np

from depth_model import Depth
from photos import DATA, colours, laser, photo

if __name__ == "__main__":
    out = DATA / "out"
    out.mkdir(exist_ok=True)

    # 1. the zoom trick, with the network that answers in metres
    net = Depth("metric")
    for name in ["desk", "hall", "lamp", "plant"]:
        picture, depth = photo(name), laser(name)
        h, w = depth.shape
        middle = np.s_[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        known = depth[middle] > 0
        whole = np.median(net(picture)[middle][known])
        alone = np.median(net(picture[middle])[known])
        print(f"{name:6s} middle of the photo: laser {np.median(depth[middle][known]):.2f} m, "
              f"whole photo {whole:.2f} m, cut out {alone:.2f} m")

    # 2. the picture on the wall
    net = Depth("relative")
    whole = photo("picture")
    part = np.s_[330:768, 0:420]
    cv2.imwrite(str(out / "wall_whole.png"), colours(net(whole)))
    cv2.imwrite(str(out / "wall_cut.png"), colours(net(whole[part])))
    true = laser("picture")[part]
    print("the picture on the wall, laser: from %.2f to %.2f m" % tuple(np.percentile(true, [5, 95])))
