"""two_places.py : a trick. Four photos of the village and four photos of a desk, in one pass.

What it needs:   see village.py, and the desk film of part 31
What to expect:  the network does not say "these are two places". It builds one world from all of them.
                 Only the confidence gets lower.
"""
import cv2
import numpy as np

from village import DATA, base_da3, look, photos, places


def desk(count):
    """Photos of another place, a desk (TUM RGB-D, freiburg2_desk), cut to the same shape."""
    files = sorted((DATA / "desk" / "rgb").glob("*.png"))
    out = [cv2.imread(str(files[i])) for i in np.linspace(0, len(files) - 1, count).round().astype(int)]
    return [p[60:420] for p in out]


if __name__ == "__main__":
    net = base_da3()
    church, table = photos(8)[::2], desk(4)
    print("only the village: confidence %.1f" % np.median(look(net, church)["depth_conf"]))
    print("only the desk:    confidence %.1f" % np.median(look(net, table)["depth_conf"]))
    both = look(net, church + table)
    print("both together:    confidence %.1f (village) and %.1f (desk)"
          % (np.median(both["depth_conf"][:4]), np.median(both["depth_conf"][4:])))
    print("where the eight cameras stand, in one world:")
    print(places(both).round(2))
    np.savez(DATA / "out" / "two_places.npz", **both)
