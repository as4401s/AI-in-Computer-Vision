"""The shortest way to ask a picture for a place. It is the code that the video shows.

What it needs:   torch, transformers, pillow, and about 10 GB of memory. The first run downloads 4.3 GB
How to run it:   python short_version.py photo.jpg "the red vehicle"
What to expect:  one line for every place, in pixels: from the left, and from the top
"""
import sys

from PIL import Image

from grounded_vqa import POINT, load, places

photo, question = Image.open(sys.argv[1]).convert("RGB"), POINT.format(sys.argv[2])
model, processor = load()

talk = [{"role": "user", "content": [
    {"type": "image", "image": photo},
    {"type": "text", "text": question}]}]
x = processor.apply_chat_template(talk, tokenize=True,
    add_generation_prompt=True, return_dict=True,
    return_tensors="pt")
y = model.generate(**x, max_new_tokens=160)

answer = processor.decode(y[0, len(x["input_ids"][0]):])
for px, py in places(answer, "point_2d"):
    print(px / 1000 * photo.width, py / 1000 * photo.height)
