"""Which laser point belongs to which pixel?

What it does : puts a camera next to the LiDAR, projects the real points of the street into its picture, and
               shows how far they slide away when the LiDAR is turned by only one degree
What it needs: numpy and opencv-python
What to expect: one point of a parked car and its pixel; an error of about 17 pixels, or 87 cm at 50 m
Run          : python code/project_points.py
"""
import cv2
import numpy as np

from lidar_street import DATA, read_street

r, xyz, light = read_street()
points = xyz[r > 0.5]                                        # x ahead, y left, z up

# --- 1. The camera: it looks at the parked car, 10 cm beside the LiDAR and 20 cm below it -------------------
K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
look = np.radians(263.0)                                    # direction of the middle of the picture
ahead = np.array([np.cos(look), np.sin(look), 0.0])
right = np.array([np.sin(look), -np.cos(look), 0.0])
R = np.stack([right, [0.0, 0.0, -1.0], ahead])               # rows: right, down, ahead
t = -R @ np.array([0.0, -0.10, -0.20])


def project(p):
    """The formula of the lesson: pixel = K (R p + t), then divide by the distance."""
    cam = p @ R.T + t
    uvw = cam @ K.T
    uv = uvw[:, :2] / uvw[:, 2:]
    ok = (cam[:, 2] > 0.5) & (uv >= 0).all(1) & (uv[:, 0] < 1280) & (uv[:, 1] < 720)
    return uv, cam[:, 2], ok


uv, distance, ok = project(points)
print("points in the picture:", int(ok.sum()), "of", len(points))
car = ok & (np.abs(uv[:, 0] - 640) < 40) & (np.abs(uv[:, 1] - 470) < 25)
i = np.flatnonzero(car)[len(np.flatnonzero(car)) // 2]
print("point:", points[i].round(2), "m")
print("pixel:", uv[i].round(1))

# --- 2. The same points with a LiDAR that is turned by one degree --------------------------------------------------
a = np.radians(1.0)
turned = points @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]).T
print("one degree wrong:", round(float(abs(project(turned)[0][i, 0] - uv[i, 0])), 1), "pixels,",
      round(50 * np.tan(a) * 100), "cm at 50 m")

picture = np.zeros((720, 1280, 3), np.uint8)
order = np.argsort(-distance[ok])                            # far points first, near points on top
near = np.clip(255 - distance[ok] * 8, 0, 255).astype(np.uint8)
colors = cv2.applyColorMap(near.reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0]
for j in order:
    cv2.circle(picture, tuple(int(q) for q in uv[ok][j]), 2, colors[j].tolist(), -1)
cv2.imwrite(str(DATA / "points_in_the_picture.png"), picture)
print("saved data/points_in_the_picture.png")
