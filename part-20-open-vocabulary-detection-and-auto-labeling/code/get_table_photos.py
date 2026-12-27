"""Fetch 85 photos of COCO val2017 with cups, bowls, bottles, spoons, forks, knives and fruit. People have labelled them.

What it needs:   the internet (about 13 MB)
What to expect:  the folder data/table
"""
import json
from urllib.request import urlopen
from open_tools import DATA

folder = DATA / "table"
folder.mkdir(exist_ok=True)
for photo in json.loads((DATA / "table.json").read_text()):
    if not (folder / photo["file"]).exists():
        (folder / photo["file"]).write_bytes(urlopen("https://s3.amazonaws.com/images.cocodataset.org/val2017/" + photo["file"]).read())

if __name__ == "__main__":
    print(len(list(folder.glob("*.jpg"))), "photos in", folder.relative_to(DATA.parent))
