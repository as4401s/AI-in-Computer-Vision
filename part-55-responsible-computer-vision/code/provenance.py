"""
Where does this picture come from? A label that nobody can forge: provenance   (Video 55)

What it does:  1. The camera makes a fingerprint of the picture (SHA-256) and signs it with its secret key (Ed25519).
               2. Everybody can check it with the public key. One changed pixel, and the check fails.
               3. A program changes the picture, writes down what it has done, and signs again. So we get a chain.
This is the idea behind C2PA, in one small file. The real standard also has certificates, time stamps and a place inside the picture file.
What it needs: cryptography, pillow, numpy.
Run:           python provenance.py
"""
import hashlib
import json
import os

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def fingerprint(pixels):
    """64 letters and digits. The same picture always gives the same ones."""
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def sign(key, who, what, pixels, before=None):
    """One entry: who, what, the fingerprint of the picture, and the fingerprint of the entry before."""
    entry = dict(who=who, what=what, picture=fingerprint(pixels), before=before)
    text = json.dumps(entry, sort_keys=True).encode()
    return dict(entry=entry, signature=key.sign(text).hex(), me=hashlib.sha256(text).hexdigest())


def check(chain, pixels, public):
    """Is every signature right, does every entry know the one before, and does the last one fit this picture?"""
    for i, link in enumerate(chain):
        text = json.dumps(link["entry"], sort_keys=True).encode()
        try:
            public[link["entry"]["who"]].verify(bytes.fromhex(link["signature"]), text)
        except InvalidSignature:
            return f"entry {i + 1}: the signature is wrong"
        if i and link["entry"]["before"] != chain[i - 1]["me"]:
            return f"entry {i + 1}: the chain is broken"
    return "fine" if chain[-1]["entry"]["picture"] == fingerprint(pixels) else "this isn't the picture that was signed"


def main():
    photo = np.asarray(Image.open(os.path.join(HERE, "..", "data", "parking.jpg")).convert("RGB"))
    camera, editor = Ed25519PrivateKey.from_private_bytes(b"c" * 32), Ed25519PrivateKey.from_private_bytes(b"e" * 32)    # real keys are random and secret
    public = {"camera": camera.public_key(), "photo program": editor.public_key()}

    chain = [sign(camera, "camera", "taken", photo)]
    print("fingerprint:", chain[0]["entry"]["picture"][:16], "...")
    print("signature:  ", chain[0]["signature"][:16], "...")
    print("the photo from the camera:", check(chain, photo, public))

    one = photo.copy()
    one[0, 0, 0] ^= 1                                           # one colour of one pixel, one step brighter or darker
    print("\none pixel changed:", fingerprint(one)[:16], "...")
    print("the check says:", check(chain, one, public))

    brighter = np.clip(photo * 1.2, 0, 255).astype(np.uint8)
    chain.append(sign(editor, "photo program", "made brighter", brighter, chain[-1]["me"]))
    print("\nmade brighter, and signed again:", check(chain, brighter, public))
    for link in chain:
        print("  ", link["entry"]["who"] + ":", link["entry"]["what"])

    chain[1]["entry"]["what"] = "nothing"                       # somebody wants to hide the change
    print("somebody changes the entry:", check(chain, brighter, public))


if __name__ == "__main__":
    main()
