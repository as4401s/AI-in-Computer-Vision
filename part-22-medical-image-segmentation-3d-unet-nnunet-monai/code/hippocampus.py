"""The data: 260 small MRI blocks of the hippocampus, with the outlines of an expert, and the MONAI transforms.

What it needs:   monai, nibabel, numpy; 28 MB are fetched in the first run (Medical Segmentation Decathlon, CC BY-SA 4.0)
What to expect:  imported by the other scripts
"""
import json
import pathlib
import tarfile
import urllib.request

from monai import transforms as T

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
SCANS = DATA / "Task04_Hippocampus"
URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar"
NAMES = ["background", "front part", "back part"]
PATCH = (40, 56, 40)


def fetch():
    """Fetches and unpacks the scans, only once."""
    if not SCANS.is_dir():
        print("fetching 28 MB")
        urllib.request.urlretrieve(URL, DATA / "x.tar")
        with tarfile.open(DATA / "x.tar") as t:
            t.extractall(DATA, filter="data")


def lists():
    """210 patients for the training, 50 other ones for the test: always whole patients, never single slices."""
    fetch()
    all_ = sorted(json.load(open(SCANS / "dataset.json"))["training"], key=lambda r: r["image"])
    all_ = [{k: str(SCANS / r[k]) for k in ("image", "label")} for r in all_]
    return [r for i, r in enumerate(all_) if i % 26 > 4], [r for i, r in enumerate(all_) if i % 26 <= 4]


def steps(training):
    """The assembly line of MONAI: load, turn, resample, normalise; for the training also cut and change a little."""
    k = ["image", "label"]
    line = [T.LoadImaged(k, ensure_channel_first=True),                      # read the file
            T.Orientationd(k, axcodes="RAS", labels=None),                   # the same direction for every scan
            T.Spacingd(k, pixdim=(1, 1, 1), mode=("bilinear", "nearest")),   # 1 mm in every direction
            T.NormalizeIntensityd("image"),                                  # mean 0, spread 1
            T.SpatialPadd(k, PATCH)]                                         # not smaller than one patch
    if training:
        line += [T.RandCropByLabelClassesd(k, "label", PATCH, ratios=[1, 1, 1],
                                            num_classes=3, num_samples=2),      # every name comes up equally often
                 T.RandFlipd(k, 0.5, spatial_axis=0),
                 T.RandRotated(k, 0.3, 0.3, 0.3, prob=0.3, mode=("bilinear", "nearest")),
                 T.RandZoomd(k, 0.3, min_zoom=0.85, max_zoom=1.2, mode=("trilinear", "nearest")),
                 T.RandScaleIntensityd("image", 0.25, prob=0.5),
                 T.RandGaussianNoised("image", prob=0.2, std=0.1)]
    return T.Compose(line)
