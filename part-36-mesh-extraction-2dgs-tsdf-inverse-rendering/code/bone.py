"""bone.py : marching cubes on a CT scan. All bright places become a bone in 3D.

What it needs:   numpy, open3d, nibabel, scikit-image, and one CT scan (see data/README.md)
What to expect:  some seconds, and a mesh data/out/bone.ply. This is a teaching example, not medical advice.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import open3d as o3d
from skimage.measure import marching_cubes

OUT = Path(__file__).resolve().parents[1] / "data" / "out"
BONE = 250                                                               # Hounsfield units: bone is brighter than this
PART = 190                                                               # the first 190 slices: hips and lower back

scan = nib.load(sys.argv[1] if len(sys.argv) > 1 else OUT.parent / "ct.nii.gz")
body = scan.get_fdata(dtype=np.float32)[..., :PART]
corners, triangles, normals, _ = marching_cubes(body, BONE, spacing=scan.header.get_zooms()[:3])
mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(corners), o3d.utility.Vector3iVector(triangles[:, ::-1]))
groups, sizes, _ = mesh.cluster_connected_triangles()                     # small loose pieces are noise, cables or vessels
mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(groups)] < 30000)
mesh.remove_unreferenced_vertices()
mesh = mesh.filter_smooth_taubin(10)
mesh.compute_vertex_normals()
OUT.mkdir(exist_ok=True)
o3d.io.write_triangle_mesh(str(OUT / "bone.ply"), mesh)
print("CT scan: %d x %d x %d places" % body.shape)
print("{:,} corners, {:,} triangles".format(len(mesh.vertices), len(mesh.triangles)))
