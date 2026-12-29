"""fuse.py : many depth pictures become one solid surface. TSDF fusion and marching cubes with Open3D.

What it needs:   numpy, opencv-python, open3d, and the office film with its depth pictures (see data/README.md)
What to expect:  less than a minute, and a mesh data/out/office.ply that you can open in Blender or MeshLab

  python fuse.py               # 240 pictures, voxels of 1 centimetre
  python fuse.py 60 0.03       # 60 pictures, voxels of 3 centimetres
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "out"
LENS = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1.]])       # the lens of this camera, from the data set
RGB8 = o3d.pipelines.integration.TSDFVolumeColorType.RGB8                 # every voxel also keeps a colour


def fuse(photos, depths, views, K, voxel=.01):
    """Every depth picture is added to a room of voxels. Then marching cubes takes out the skin."""
    h, w = depths[0].shape
    lens = o3d.camera.PinholeCameraIntrinsic(w, h, K)
    room = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=4 * voxel, color_type=RGB8)
    for photo, depth, view in zip(photos, depths, views):
        picture = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(photo), o3d.geometry.Image(depth),
            depth_scale=1, depth_trunc=4, convert_rgb_to_intensity=False)
        room.integrate(picture, lens, view)         # every voxel: the mean
    return room.extract_triangle_mesh()             # marching cubes


def office(count):
    """Photos, depth pictures in metres, and where the camera was (4 x 4 tables), spread over the whole film."""
    colour = sorted((DATA / "office" / "rgb").glob("*.jpg")) or sorted((DATA / "office" / "rgb").glob("*.png"))
    depth = sorted((DATA / "office" / "depth").glob("*.png"))
    truth = np.loadtxt(DATA / "office" / "groundtruth.txt")
    times = np.array([float(c.stem) for c in colour])
    want = np.linspace(times[0], times[-1], count)                        # evenly over the whole film
    stamps = np.array([float(d.stem) for d in depth])
    photos, depths, views = [], [], []
    for d in sorted({int(np.abs(stamps - t).argmin()) for t in want}):
        t = stamps[d]
        near = np.abs(times - t).argmin()                                 # the photo of the same moment
        row = truth[np.abs(truth[:, 0] - t).argmin()]
        if abs(times[near] - t) > .02 or abs(row[0] - t) > .02:
            continue
        x, y, z, w = row[4:]
        view = np.eye(4)
        view[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        view[:3, 3] = row[1:4]
        photos.append(cv2.cvtColor(cv2.imread(str(colour[near])), cv2.COLOR_BGR2RGB))
        depths.append(cv2.imread(str(depth[d]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000)
        views.append(np.linalg.inv(view))
    return photos, depths, views


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    voxel = float(sys.argv[2]) if len(sys.argv) > 2 else .01
    OUT.mkdir(exist_ok=True)
    photos, depths, views = office(count)
    start = time.time()
    mesh = fuse(photos, depths, views, LENS, voxel)
    print("%d depth pictures, voxels of %.0f cm, %.0f seconds" % (len(photos), 100 * voxel, time.time() - start))
    groups, sizes, _ = mesh.cluster_connected_triangles()                 # small loose pieces are noise
    mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(groups)] < 200)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print("{:,} corners, {:,} triangles".format(len(mesh.vertices), len(mesh.triangles)))
    name = "office" if voxel == .01 else "office_%dcm" % round(100 * voxel)
    o3d.io.write_triangle_mesh(str(OUT / f"{name}.ply"), mesh)
