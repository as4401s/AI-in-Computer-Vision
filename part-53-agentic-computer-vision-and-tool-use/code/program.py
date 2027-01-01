"""
A program for every question, like ViperGPT   (Video 53)

What it does:  our small language model never sees the photo. It reads the question, and it writes a short Python program that uses
               our tools. We print the program, run it, and see what comes out. Good questions work. Others fail without a word.
What it needs: everything that tools.py needs.
Careful:       this runs code that a model has written. Here, the program only gets a handful of names, and nothing else.
Run:           python program.py ../data/desk.jpg "Is the cup or the bottle nearer to the camera?"
"""
import re
import sys

from PIL import Image

import tools as T

RULES = """You write short Python programs that answer a question about a photo. Use only these functions:
find(photo, "name") -> a list of boxes
crop(photo, box) -> a smaller photo
ask(photo, "question") -> a short text, good for small crops
distance(photo, box) -> metres
Write the function answer(photo). Only code, no explanation.
Question: """


def main(name, question):
    photo = Image.open(name).convert("RGB")
    code = re.sub(r"```(python)?", "", T.ask(RULES + question, longest=220)).strip()
    print(code, "\n")
    metres = T.depth(photo)

    def find(photo, thing):
        boxes = [b for b, s in sorted(T.find(photo, thing.rstrip("s").lower()), key=lambda x: -x[1])]
        print(f"  find {thing}: {len(boxes)} {[[round(v) for v in b] for b in boxes[:3]]}")
        return boxes

    def distance(photo, box):
        print(f"  distance: {metres(box):.2f} m")
        return metres(box)

    def crop(photo, box):
        return photo.crop([round(v) for v in box])

    def ask(photo, question):
        answer = T.ask(question, photo, 30)
        print(f"  ask {question}: {answer}")
        return answer

    names = {"__builtins__": {"len": len, "print": print, "min": min, "max": max, "float": float, "round": round}, "find": find, "crop": crop, "ask": ask, "distance": distance}
    exec(code, names)
    print("->", names["answer"](photo))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
