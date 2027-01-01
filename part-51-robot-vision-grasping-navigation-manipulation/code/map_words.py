"""A map that understands words. Ask the office where something is.

The detector OWLv2 has looked at 251 pictures of a real office. Every thing that it saw at least three times
has a place in the room, and a list of 512 numbers that say what it looks like. A sentence becomes 512 numbers, too.
So we look for the thing whose list fits best to the sentence. (The same idea as in ConceptFusion.)

    python map_words.py "scissors"
    python map_words.py                    # 30 questions: 20 with the name, 10 without it

Needs: pip install torch transformers. The pictures: TUM RGB-D data set, freiburg3_long_office_household (CC BY 4.0).
"""
import json, os, sys
import numpy as np
import torch
from transformers import Owlv2Processor, Owlv2ForObjectDetection

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "office")
MODEL = os.environ.get("OWL", "google/owlv2-base-patch16-ensemble")

D = np.load(os.path.join(FOLDER, "things.npz"))
things = D["list512"].astype(np.float32)                           # 123 things, 512 numbers for each
prepare = Owlv2Processor.from_pretrained(MODEL)
model = Owlv2ForObjectDetection.from_pretrained(MODEL).eval()


def ask(words):
    """which thing fits best to the sentence?"""
    x = prepare(text=[["a photo of " + words]], return_tensors="pt")
    with torch.no_grad():
        t = model.owlv2.get_text_features(**x)
    t = getattr(t, "pooler_output", t).numpy()[0]
    t /= np.linalg.norm(t)
    score = (things @ t + D["shift"]) * D["scale"]                 # the dot product: how similar are the two lists?
    return int(score.argmax())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        i = ask(sys.argv[1])
        print(f"'{sys.argv[1]}': thing {i}, at {D['place'][i].round(2)} m, about {D['size'][i] * 100:.0f} cm large, seen in {D['seen'][i]} pictures")
        sys.exit()
    good = []
    for k, q in enumerate(json.load(open(os.path.join(FOLDER, "questions.json")))):
        i = ask(q["ask"])
        good.append(i in q["right"])                               # we have looked at the picture of every answer
        print("right" if good[-1] else "WRONG", f"{q['ask']:40s} at {D['place'][i].round(2)}")
        if k in (19, 29):
            print(f"--- {'with' if k == 19 else 'without'} the name: {sum(good[-20 if k == 19 else -10:])} of {20 if k == 19 else 10}\n")
