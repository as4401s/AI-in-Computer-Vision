"""answer.py : layer 3. The scene graph, five spatial tools, and a language model that picks the right one.

What it needs:   numpy, scipy, torch, transformers, and FOLDER/things.json + map.npz (made by map3d.py). The language model is
                 Qwen3-VL-2B (4.3 GB, Apache 2.0), downloaded at the first start. About 8 GB of memory, no graphics card.
What to expect:  10 to 60 seconds for one question on a small computer

  python answer.py ../data/table1 graph
  python answer.py ../data/table1 "How far is the mug from the alarm clock?"
  python answer.py ../data/table1 "Can the arm carry the small box to the crate?"
"""
import json
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import robot

TALKER = os.environ.get("TALKER", "Qwen/Qwen3-VL-2B-Instruct")
CUBE, MARGIN = .01, .05                                                # a cube of the map: 1 cm. So much room do we want around the arm: 5 cm
MENU = """You help a robot arm at a table. You don't see the table, but you have tools that look into an exact 3D map. The tools are:
distance: how far is it from one thing to another thing?
nearest: which thing is closest to a thing?
carry: can the arm carry a thing over to another thing?
space: is there room for a thing behind another thing?
list: how many things are on the table, and what are they?
Question: {question}
Which tool fits best to this question? Reply with one word only."""


class Map:
    """The map of layer 2, with answers to questions about places: spatial queries."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.things = json.load(open(self.folder / "things.json"))
        z = np.load(self.folder / "map.npz")
        self.state, self.corner = z["state"], z["corner"]
        for t in self.things:
            t["points"] = np.array(t["cubes"])
            t["tree"] = cKDTree(t["points"])
        for name in {t["name"] for t in self.things}:                  # two boxes? then one is the big box, and one is the small box
            same = sorted((t for t in self.things if t["name"] == name), key=lambda t: -np.prod(np.array(t["high"]) - t["low"]))
            if len(same) == 2:
                same[0]["name"], same[1]["name"] = "big " + name, "small " + name
            elif len(same) > 2:
                for k, t in enumerate(same):
                    t["name"] = f"{name} {k + 1}"

    def names(self):
        return [t["name"] for t in self.things]

    def find(self, words):
        """The thing whose name fits best to some words."""
        words = set(re.findall(r"[a-z]+", str(words).lower())) - {"the", "a", "toy"}
        if "box" in words or "parcel" in words:
            words |= {"cardboard", "box"}
        score = [len(words & set(t["name"].split())) - .01 * len(t["name"].split()) for t in self.things]
        return self.things[int(np.argmax(score))] if max(score) > .5 else None

    def mentioned(self, question):
        """The things that are named in the question, in the same order."""
        words, hits = re.findall(r"[a-z]+", question.lower()), []
        for t in self.things:
            *before, noun = t["name"].split()
            twins = [o for o in self.things if o["name"].split()[-1] == noun]
            for k, w in enumerate(words):
                near = words[max(0, k - 2):k]
                if w == noun and (len(twins) == 1 or any(b in near for b in before if b != "cardboard")):
                    hits.append((k, t["name"]))
                    break
        return [name for _, name in sorted(hits)]

    def gap(self, a, b):
        """From surface to surface, in metres."""
        return max(0, float(a["tree"].query(b["points"])[0].min()) - CUBE / 2)

    def graph(self, near=.12):
        """The scene graph: every thing is a dot, and an edge says how two things belong together."""
        edges = []
        for i, a in enumerate(self.things):
            for b in self.things[i + 1:]:
                d = self.gap(a, b)
                if d < near:
                    edges.append((a["name"], "next to", b["name"], round(d * 100)))
        return edges

    def solid(self):
        """All full cubes, whatever they are. A thing without a name is in the way, too."""
        middle = np.argwhere(self.state == 2) * CUBE + self.corner + CUBE / 2
        middle = middle[middle[:, 2] > .035]                           # the table itself doesn't count
        middle = middle[cKDTree(middle).query(middle, 5)[0][:, -1] < .025]     # and a cube that is all alone is only noise
        return np.concatenate([middle, *[t["points"] for t in self.things]])

    def carry(self, a, b, height):
        """The arm knows its own shape and its way. So where does it come closest to something?"""
        size = np.array(a["high"]) - a["low"]
        start, goal = np.r_[a["middle"][:2], 0], np.r_[b["middle"][:2], .015]
        rows = robot.way(start, goal, height, size[2])
        if rows is None:
            return dict(reach=False)
        solid, best = self.solid(), dict(reach=True, gap=9., thing="", row=0, rows=rows)
        for t, room in ((a, .05), (b, .02)):                           # without the thing that we carry, and without the goal
            inside = ((solid > np.array(t["low"]) - room) & (solid < np.array(t["high"]) + room)).all(1)
            solid = solid[~inside & (t["tree"].query(solid)[0] > .03)]
        tree, box = cKDTree(solid), self.block(size)
        for i in range(0, len(rows), 3):
            arm = robot.surface(rows[i, :7], without=("link0",))[::4]
            for points in (arm, box + rows[i, 7:]):
                d, k = tree.query(points)
                room = max(0., float(d.min()) - CUBE / 2)
                if room < best["gap"]:
                    best.update(gap=room, row=i, place=solid[k[d.argmin()]])
        away = [(t["tree"].query(best["place"])[0], t["name"]) for t in self.things]
        best["thing"] = min(away)[1] if min(away)[0] < .05 else "something without a name"
        return best

    @staticmethod
    def block(size, step=.015):
        axes = [np.linspace(-s / 2, s / 2, max(2, int(s / step))) for s in size[:2]] + [np.linspace(0, size[2], max(2, int(size[2] / step)))]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    def space(self, a, b):
        """Is there room for a, right behind b? Behind means: on the side of the arm. Three answers are possible: free, full, or never seen."""
        size = np.array(a["high"]) - a["low"] + .03
        x1, y = b["low"][0] - .02, b["middle"][1]
        lo = np.floor((np.array([x1 - size[0], y - size[1] / 2, .01]) - self.corner) / CUBE).astype(int)
        hi = lo + np.ceil(size / CUBE).astype(int)
        part = self.state[max(0, lo[0]):hi[0], max(0, lo[1]):hi[1], max(0, lo[2]):hi[2]]
        return dict(full=float((part == 2).mean()), unseen=float((part == 0).mean()), low=(lo * CUBE + self.corner).tolist(), high=(hi * CUBE + self.corner).tolist())


@lru_cache(1)
def talker():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.utils import logging
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    return AutoModelForImageTextToText.from_pretrained(TALKER, dtype=torch.bfloat16).eval(), AutoProcessor.from_pretrained(TALKER)


def ask(question, picture=None, longest=70):
    """One question to the language model, with or without a picture. It always takes the most likely word."""
    import torch
    net, processor = talker()
    parts = ([{"type": "image", "image": picture}] if picture is not None else []) + [{"type": "text", "text": question}]
    x = processor.apply_chat_template([{"role": "user", "content": parts}], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    with torch.inference_mode():
        y = net.generate(**x, max_new_tokens=longest, do_sample=False)
    return processor.decode(y[0, len(x["input_ids"][0]):], skip_special_tokens=True).strip()


def use(world, tool, question):
    """Runs the tool that the model wants. The result is one sentence for the notes. It begins with the verdict, if there is one."""
    a, b = (world.mentioned(question) + [None, None])[:2]
    a, b = world.find(a) if a else None, world.find(b) if b else None
    number = re.search(r"(\d+) ?(?:cm|centi)", question)
    if tool == "distance" and a and b:
        return f"From the {a['name']} to the {b['name']} it is {world.gap(a, b) * 100:.0f} cm."
    if tool == "nearest" and a:
        (d, first), (e, second) = sorted((world.gap(a, t), t["name"]) for t in world.things if t is not a)[:2]
        return f"The closest thing to the {a['name']} is the {first}, {d * 100:.0f} cm away. After that comes the {second}, {e * 100:.0f} cm away."
    if tool == "carry" and a and b:
        height = int(number[1]) / 100 if number else .25
        r = world.carry(a, b, height)
        if not r["reach"]:
            return f"No, the arm can't reach that far at a height of {height * 100:.0f} cm."
        yes = "Yes" if r["gap"] >= MARGIN else "No"
        note = f"{yes}. At a height of {height * 100:.0f} cm, the closest thing is the {r['thing']}, {r['gap'] * 100:.0f} cm away. We want at least {MARGIN * 100:.0f} cm."
        while yes == "No" and height < .45:                              # too close? then the agent looks for a better way: a bit higher
            height += .05
            r = world.carry(a, b, height)
            if not r["reach"]:
                break
            if r["gap"] >= MARGIN:
                return note + f" But at a height of {height * 100:.0f} cm, it works: there, the closest thing is the {r['thing']}, {r['gap'] * 100:.0f} cm away."
        return note
    if tool == "space" and a and b:
        r = world.space(a, b)
        if r["full"] > .01:
            return f"No. There is something behind the {b['name']}."
        if r["unseen"] > .05:
            return f"I don't know. {r['unseen'] * 100:.0f} percent of the place behind the {b['name']} was never seen by any camera. Somebody has to look first."
        return f"Yes. The place behind the {b['name']} is free, and every part of it was seen."
    return f"There are {len(world.things)} things on the table: " + ", ".join(world.names()) + "."


def faithful(note, text):
    """A small critic: the words may be new, but the verdict and every number have to come from the map."""
    verdict = re.match(r"Yes|No|I don't know", note)
    return (not verdict or text.startswith(verdict[0])) and set(re.findall(r"\d+", text)) <= set(re.findall(r"\d+", note))


def answer(world, question, tell=print):
    """The model picks a tool, the tool looks into the map, and the model puts the result into words."""
    start = time.time()
    tool = re.findall(r"[a-z]+", ask(MENU.format(question=question), longest=5).lower() + " list")[0]
    tell(f"{time.time() - start:5.0f} s   the model picks:  {tool}")
    note = use(world, tool, question)
    tell(f"{time.time() - start:5.0f} s   the map says:     {note}")
    text = ask(f"Notes from an exact 3D map: {note}\nQuestion: {question}\nAnswer in one short sentence, and only with what the notes say. If the notes begin with yes, no or I don't know, begin with the same words.", longest=60)
    if not faithful(note, text):
        tell(f"{time.time() - start:5.0f} s   the critic says:  that's not what the map has said ({text})")
        text = note
    tell(f"{time.time() - start:5.0f} s   answer:           {text}")
    return text, note


if __name__ == "__main__":
    world = Map(sys.argv[1])
    if sys.argv[2] == "graph":
        for t in world.things:
            print(f"{t['name']:20s} at x {t['middle'][0] * 100:4.0f} cm, y {t['middle'][1] * 100:4.0f} cm, {t['high'][2] * 100:3.0f} cm tall, seen in {t['photos']} photos")
        for a, how, b, d in world.graph():
            print(f"   {a}  --{how}, {d} cm--  {b}")
    else:
        answer(world, sys.argv[2])
