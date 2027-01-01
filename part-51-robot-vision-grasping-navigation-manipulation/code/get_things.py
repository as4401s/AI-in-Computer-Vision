"""Downloads the robot arm and the 64 things (about 250 MB) into ../data. Needs git. Run this first.

The arm:    MuJoCo Menagerie, Franka Emika Panda (Apache 2.0)
The things: Google Scanned Objects (CC BY 4.0), prepared for MuJoCo by Kevin Zakka
"""
import json, os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
ARM = "https://github.com/google-deepmind/mujoco_menagerie.git"
THINGS = "https://github.com/kevinzakka/mujoco_scanned_objects.git"


def fetch(url, folder, paths):
    """gets only some folders of a repository, not all of it"""
    target = os.path.join(DATA, folder)
    if not os.path.exists(os.path.join(target, ".git")):
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, target], check=True)
    subprocess.run(["git", "-C", target, "sparse-checkout", "set", "--no-cone"] + paths, check=True)
    subprocess.run(["git", "-C", target, "checkout"], check=True)


if __name__ == "__main__":
    names = json.load(open(os.path.join(DATA, "things.json")))
    fetch(ARM, "arm", ["/franka_emika_panda/"])
    fetch(THINGS, "scans", [f"/models/{name}/" for name in names])
    print("ready:", len(names), "things")
