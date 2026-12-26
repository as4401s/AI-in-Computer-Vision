"""The shortest complete example: find objects without any clean-up.

What it needs:   ultralytics (the small network is downloaded once, 5 MB), opencv-python
What to expect:  the shape of the answer, and one line per object
Try your own:    python code/nms_free.py my_photo.jpg
"""
import sys
from ultralytics import YOLO
from yolo_tools import photo

model = YOLO("yolo26n.pt")                                   # n means nano, the smallest version
image = photo(sys.argv[1] if len(sys.argv) > 1 else "road.jpg")
result = model.predict(image, nms=False, conf=0.25, verbose=False)[0]      # use the second head, without NMS
print("answer:", list(result.boxes.data.shape), "= objects x (four sides, score, name)")
for box in result.boxes:
    left, top, right, bottom = [round(v) for v in box.xyxy[0].tolist()]
    print(f"{model.names[int(box.cls)]:14s} score {float(box.conf):.2f}   box {left}, {top}, {right}, {bottom}")
