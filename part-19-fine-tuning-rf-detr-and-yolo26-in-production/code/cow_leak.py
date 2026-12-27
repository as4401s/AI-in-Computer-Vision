"""Twins between training and test in a public dataset: cows, filmed by a drone.

What it needs:   the package huggingface_hub, and the internet (it only reads the list of the file names, no photos)
What to expect:  how many test photos have a very similar neighbour in the training
Dataset:         LibreYOLO/aerial-cows on Hugging Face
"""
import re
from huggingface_hub import list_repo_files

photos = {"train": {}, "test": {}}                             # for every video: the numbers of its photos
for name in list_repo_files("LibreYOLO/aerial-cows", repo_type="dataset"):
    found = re.match(r"(train|test)/images/(.+)[-_](\d+)_jpg", name)      # for example test/images/DJI_0045_MOV-13_jpg...
    if found:
        part, video, number = found.groups()
        photos[part].setdefault(video, set()).add(int(number))

pairs = [(video, number) for video, numbers in photos["test"].items() for number in numbers]
print("Photos in the training:", sum(len(v) for v in photos["train"].values()), " in the test:", len(pairs))
for far in (1, 3):
    twins = sum(any(abs(number - n) <= far for n in photos["train"].get(video, ())) for video, number in pairs)
    print(f"Test photos with a training photo of the same video, at most {far} number{'s' if far > 1 else ''} away: {twins}")
