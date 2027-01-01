"""
Two hundred painted faces: how often is a face recognition program wrong?   (Video 55)

What it does:  a small network (SFace) turns every face into 128 numbers. Two faces are "the same person" if their numbers are similar enough.
               We have 200 faces from old paintings, and the same paintings once more, as a bad camera would see them: small, dark, noisy.
               1. one against one: is the same painting recognised?
               2. one against many: somebody walks by who isn't on the list. Does the program say a name?
What it needs: opencv-python, numpy, data/faces.npz (paintings of The Met and the Cleveland Museum of Art, CC0), and the network
               face_recognition_sface_2021dec.onnx from the OpenCV model zoo (Apache 2.0). Put it into the folder data.
Run:           python faces.py
What you see:  one line for every limit. 0.363 is the limit that the makers of the network suggest for photos.
"""
import os

import cv2
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def numbers(network, faces):
    """Every face (112 x 112) becomes 128 numbers. We bring them all to length 1, so we can compare them with one multiplication."""
    e = np.array([network.feature(f)[0].copy() for f in faces])
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    f = np.load(os.path.join(DATA, "faces.npz"))
    network = cv2.FaceRecognizerSF.create(os.path.join(DATA, "face_recognition_sface_2021dec.onnx"), "")
    the_list, camera = numbers(network, f["clear"]), numbers(network, f["camera"])
    alike = camera @ the_list.T                                 # row: who walks by, column: who is on the list
    same = np.diag(alike)
    others = alike.copy()
    np.fill_diagonal(others, -1)                                # as if the person who walks by wasn't on the list
    print("faces that were not found at all by the camera:", int((f["camera"].reshape(len(same), -1).max(1) == 0).sum()))
    print("limit   on the list: recognised   not on the list: gets a wrong name")
    for limit in (.363, .4, .45, .5, .55):
        print(f"{limit:.3f}{(same > limit).sum():16d} of {len(same)}{(others.max(1) > limit).sum():25d} of {len(same)}")
    pairs = (the_list @ the_list.T)[np.triu_indices(len(same), 1)]
    print(f"{len(pairs):,} pairs of different people, and {(pairs > .363).sum():,} of them look like the same person")


if __name__ == "__main__":
    main()
