"""mesh_of_blobs.py : makes a mesh from our own blobs, one time from thick blobs and one time from flat ones.

What it needs:   numpy, open3d, the depth pictures of train_flat.py, and data/out/office.ply (made by fuse.py)
What to expect:  one or two minutes. The desk of the flat blobs is much smoother.
"""
from pathlib import Path

import numpy as np
import open3d as o3d

from fuse import DATA, OUT, fuse

PART34 = next(Path(__file__).resolve().parents[2].glob("part-34*"))
VOXEL = .015
FREE = [-1.36, -1.11, -0.81, -0.61]                                     # a free part of the desk, 25 x 20 centimetres, in metres


def into_metres(views, which):
    """COLMAP does not know metres. We lay its cameras over the true places of the data set."""
    names = sorted((DATA / "office" / "rgb").glob("*.jpg")) or sorted((DATA / "office" / "rgb").glob("*.png"))
    times = np.array([float(names[i].stem) for i in which])
    truth = np.loadtxt(DATA / "office" / "groundtruth.txt")
    b = np.stack([np.interp(times, truth[:, 0], truth[:, i]) for i in (1, 2, 3)], 1)
    a = np.linalg.inv(views)[:, :3, 3]
    ma, mb = a.mean(0), b.mean(0)
    U, D, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    keep = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])                 # a turn, not a mirror
    turn = U @ keep @ Vt
    size = (D * np.diag(keep)).sum() / ((a - ma) ** 2).sum()
    step = mb - size * turn @ ma
    print("cameras: %.1f cm away from the true path" % (100 * np.linalg.norm(size * a @ turn.T + step - b, axis=1).mean()))
    return size, turn, step


def moved(views, size, turn, step):
    """The same cameras, in metres."""
    out = np.tile(np.eye(4), (len(views), 1, 1))
    for v, o in zip(views, out):
        o[:3, :3] = v[:3, :3] @ turn.T
        o[:3, 3] = size * v[:3, 3] - o[:3, :3] @ step
    return out


def desk_only(points, middle, reach=1.0):
    """Places on the desk: close to its middle, and at the height of its top or a little above."""
    d = points - middle
    return points[(np.linalg.norm(d[:, :2], axis=1) < reach) & (np.abs(d[:, 2]) < .12)]


def how_flat(mesh, top):
    """We look from above on a free part of the desk, one ray per square centimetre. How far is it from a flat plane?"""
    x, y = [a.ravel() for a in np.meshgrid(np.arange(FREE[0], FREE[1], .01), np.arange(FREE[2], FREE[3], .01))]
    ray = np.stack([x, y, np.full(len(x), top + .085), 0 * x, 0 * x, 0 * x - 1], 1)
    room = o3d.t.geometry.RaycastingScene()
    room.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    z = ray[:, 2] - room.cast_rays(o3d.core.Tensor(ray.astype(np.float32)))["t_hit"].numpy()
    A = np.stack([x, y, np.ones(len(x))], 1)
    plane = np.linalg.lstsq(A, z, rcond=None)[0]
    return np.abs(z - A @ plane).mean()


if __name__ == "__main__":
    start = np.load(PART34 / "data" / "out" / "office" / "start.npz")
    size, turn, step = into_metres(start["views"], start["which"])
    camera = o3d.io.read_triangle_mesh(str(OUT / "office.ply"))
    exact = o3d.t.geometry.RaycastingScene()
    exact.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(camera))
    heights = np.asarray(camera.vertices)
    up = np.asarray(camera.compute_vertex_normals().vertex_normals)[:, 2] > .95
    places = np.linalg.inv(moved(start["views"], size, turn, step))
    look = places[:, :3, 3] + 1.6 * places[:, :3, 2]
    near = np.linalg.norm(heights[:, :2] - np.median(look[:, :2], 0), axis=1) < 1.2
    count, edges = np.histogram(heights[up & near, 2], 200)                # most flat places have the height of the desk
    floor = edges[0] + .4
    count[edges[:-1] < floor] = 0
    top = edges[count.argmax()]
    middle = np.array([*np.median(heights[up & near & (np.abs(heights[:, 2] - top) < .03), :2], 0), top])
    print("the desk: middle", middle.round(2))
    print("depth camera: the free part of the desk is %.1f mm away from a flat plane" % (1000 * how_flat(camera, top)))
    for name in ("thick", "flat"):
        z = np.load(OUT / f"depth_{name}.npz")
        mesh = fuse(list(z["colour"]), list((z["depth"] * size).astype(np.float32)), moved(z["views"], size, turn, step), z["K"], VOXEL)
        groups, sizes, _ = mesh.cluster_connected_triangles()
        mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(groups)] < 200)
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(OUT / f"desk_{name}.ply"), mesh)
        p = desk_only(np.asarray(mesh.vertices), middle)
        away = exact.compute_distance(o3d.core.Tensor(p.astype(np.float32))).numpy()
        print("%-5s blobs: {:,} triangles, the free part of the desk is %.1f mm away from a flat plane".format(len(mesh.triangles)) % (name, 1000 * how_flat(mesh, top)))
        print("             the whole desk with its things: %.1f cm away from the depth camera" % (100 * away.mean()))
