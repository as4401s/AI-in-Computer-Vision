"""From the picture of one camera to a small map, seen from above.

How to run it:   python birds_eye.py
What you need:   pip install torch transformers pillow
What you get:    birds_eye.png: on the left the street with the boxes, on the right our map.

It uses the same two steps as detect.py: find the cars, and look where their tyres touch the road.
Every line of the map is 10 metres. Far away, the dots are less exact, because one pixel means many metres there.
"""
from PIL import Image, ImageDraw
from transformers import pipeline

F, CX, CY, HEIGHT = 1970, 970, 483, 2.12              # our camera: focal length, middle, horizon, metres above the road
SCALE, AHEAD, SIDE = 9, 80, 30                        # pixels for one metre, and how far the map goes

image = Image.open("../data/street.jpg").convert("RGB")
things = pipeline("object-detection", "PekingU/rtdetr_v2_r18vd")(image, threshold=0.5)

street, pen = image.copy(), None
pen = ImageDraw.Draw(street)
world = Image.new("RGB", (2 * SIDE * SCALE, AHEAD * SCALE), (11, 18, 38))
chart = ImageDraw.Draw(world)
for metres in range(0, AHEAD, 10):
    y = world.height - metres * SCALE
    chart.line([(0, y), (world.width, y)], fill=(38, 51, 92))
    chart.text((6, y - 14), f"{metres} m", fill=(143, 160, 204))
chart.rectangle([world.width / 2 - 9, world.height - 22, world.width / 2 + 9, world.height], fill=(255, 255, 255))

for t in things:
    b = t["box"]
    if t["label"] not in ("car", "truck", "bus", "person", "bicycle", "motorcycle") or b["ymax"] <= CY + 5:
        continue
    ahead = F * HEIGHT / (b["ymax"] - CY)             # the same formula as in the video
    right = ((b["xmin"] + b["xmax"]) / 2 - CX) * ahead / F
    colour = (92, 224, 160) if t["label"] == "person" else (255, 210, 63)
    pen.rectangle([b["xmin"], b["ymin"], b["xmax"], b["ymax"]], outline=colour, width=5)
    x, y = world.width / 2 + right * SCALE, world.height - ahead * SCALE
    if ahead < AHEAD and abs(right) < SIDE:
        chart.ellipse([x - 7, y - 7, x + 7, y + 7], fill=colour)
        chart.text((x + 10, y - 8), f"{t['label']} {ahead:.0f} m", fill=(233, 238, 250))

street = street.resize((round(street.width * world.height / street.height), world.height))
both = Image.new("RGB", (street.width + world.width, world.height))
both.paste(street, (0, 0))
both.paste(world, (street.width, 0))
both.save("birds_eye.png")
print("saved: birds_eye.png,", len(things), "things found")
