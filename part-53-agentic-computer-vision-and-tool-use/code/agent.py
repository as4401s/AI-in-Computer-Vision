"""
A detective that looks twice: a small vision agent with a critic   (Video 53)

What it does:  you ask a question about a photo. The agent picks a tool, uses it, and then a critic asks: can that be right?
               If not, the agent goes closer, or takes the lamp, and tries again. All of it is a graph, built with LangGraph.
What it needs: langgraph, and everything that tools.py needs. About 8 GB of memory. No graphics card.
Run:           python agent.py ../data/donuts.jpg "How many donuts are on this tray?"
               python agent.py ../data/shelf.jpg  "Where is parcel 2002 1757, and how far away is it?"
What you see:  the diary of the detective, step by step, and at the end the answer. The marked photo is saved as evidence.jpg.
"""
import json
import re
import sys
import time
from typing import TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph
from PIL import Image, ImageDraw

import tools as T

MOST = 4                                    # so often may the agent try, then it has to be honest

MENU = """You are a detective who answers questions about a photo. You have these tools:
count(thing): finds every thing of one kind and counts them. Example: count("dogs")
read(number_or_place): zooms in on labels and reads small text. Use it for numbers, names and codes, and to find a label.
measure(thing): gives the distance to a thing in metres.
light(place): makes a dark part of the photo brighter.
done(): all parts of the question are answered in the notes.
Choose the one tool that is needed next. Reply with JSON only, like {"tool": "count", "what": "dogs"}.
"""


class Notebook(TypedDict, total=False):
    """The state: everything that the agent knows. Every step reads it, and writes into it."""
    question: str
    photo: Image.Image                      # the photo, and after the lamp: the brighter photo
    tool: str                               # which tool, and for what
    what: str
    used: list                              # the tools that we have already used
    zoom: int                               # 1: the whole photo, 2: four parts, 3: nine parts
    found: list                             # boxes, and how sure the detector is
    numbers: dict                           # box number -> the number on the label
    close: bool                             # did we read them in the big photo?
    count: int
    facts: list                             # what we know for sure, in words
    problem: str                            # what the critic doesn't like
    tries: int
    lamp: bool                              # is the lamp on already?
    target: list                            # the box that we talk about
    diary: list


def tell(n, line):
    print(f"{time.time() - START_TIME:6.0f} s  {line}", flush=True)
    return n.get("diary", []) + [line]


def think(n):
    """The model reads the question and the notes, and picks the next tool. A tool that it has already used is not on the menu any more."""
    used = n.get("used", [])
    menu = "\n".join(line for line in MENU.splitlines() if line.split("(")[0] not in used)
    notes = "\n".join(n.get("facts", [])) or "nothing yet"
    answer = T.ask(f"{menu}\nQuestion: {n['question']}\nNotes so far: {notes}", longest=40)
    found = re.search(r'"tool"\s*:\s*"(\w+)".*?(?:"what"\s*:\s*"([^"]*)")?\s*}', answer, re.S)
    tool, what = (found[1], found[2] or "") if found and found[1] not in used else ("done", "")
    return {"tool": tool, "what": what, "used": used + [tool], "zoom": 1, "found": [], "numbers": {}, "close": False, "count": -1, "problem": "", "tries": 0,
            "diary": tell(n, f"think    {tool}({what})")}


def perceive(n):
    """The tool runs, and writes down what it has found."""
    tool, photo, zoom = n["tool"], n["photo"], n["zoom"]
    if tool == "count":
        found = T.find(photo, n["what"].rstrip("s").lower(), zoom, n["found"])
        return {"found": found, "diary": tell(n, f"perceive zoom {zoom}: {len(found)} {n['what']}")}
    if tool == "read":
        found = T.find(photo, "label", max(2, zoom), n["found"])
        small, k = T.smaller(photo), min(1, T.SMALL / photo.width)
        numbers, wanted = {}, re.sub(r"\D", "", n["what"]) or re.sub(r"\D", "", n["question"])
        for box, _ in found:                # what we have read well, in the big photo, stays as it is
            old = [v for b, v in n["numbers"].values() if abs(b[0] - box[0]) + abs(b[1] - box[1]) < 30 and T.is_right(v)] if n.get("close") else []
            number = old[0] if old else T.read_number(small, [v * k for v in box]) if zoom == 1 else T.read_number(photo, box)
            numbers[len(numbers)] = (box, number)
            if number == wanted and T.is_right(number):     # there it is, so we can stop reading
                break
        good = sum(T.is_right(v) for _, v in numbers.values())
        return {"found": found, "numbers": numbers, "close": zoom > 1, "diary": tell(n, f"perceive zoom {zoom}: {len(found)} labels, {len(numbers)} read, {good} pass the check digit")}
    if tool == "measure":
        box = n.get("target") or (T.find(photo, n["what"].rstrip("s").lower(), 2) or [(None, 0)])[0][0]
        if box is None:
            return {"target": None, "diary": tell(n, "perceive nothing to measure")}
        metres = T.depth(photo)(box)
        return {"target": box, "count": metres, "diary": tell(n, f"perceive the depth network says {metres:.2f} metres")}
    if tool == "light":
        return {"photo": T.light(photo), "lamp": True, "diary": tell(n, "perceive the lamp is on")}
    return {"diary": tell(n, "perceive nothing to do")}


def critic(n):
    """Can this be right? The critic never answers the question. It looks for a second, independent opinion."""
    tool, facts, problem, count = n["tool"], list(n.get("facts", [])), "", n["count"]
    if tool == "count":
        if len(n["found"]) != count:
            problem = "only one look so far" if count < 0 else f"{count} or {len(n['found'])}? the two looks don't agree"
        elif T.dark_part(n["photo"]) and not n.get("lamp"):
            problem = "one part of the photo is dark"
        else:
            facts.append(f"There are {count} {n['what']}.")
        count = len(n["found"])
    elif tool == "read":
        wanted = re.sub(r"\D", "", n["what"]) or re.sub(r"\D", "", n["question"])
        bad = [v for _, v in n["numbers"].values() if not T.is_right(v)]
        hit = [b for b, v in n["numbers"].values() if v == wanted and T.is_right(v)]
        if hit:
            place = T.read_place(n["photo"], hit[0])
            facts.append(f"Parcel {wanted} stands at place {place}.")
            return {"facts": facts, "problem": "", "target": hit[0], "diary": tell(n, f"critic   {wanted} is there, and its check digit is right. It stands at {place}")}
        if bad and n["zoom"] < 3:
            problem = f"{len(bad)} numbers have a wrong check digit"
        elif T.dark_part(n["photo"]) and not n.get("lamp"):
            problem = "not found, but one part of the photo is dark"
        elif n["zoom"] < 3:
            problem = "not found, so let's go closer"
        else:
            facts.append(f"Parcel {wanted} is not on this shelf.")
    elif tool == "measure" and n.get("target"):
        labels = [b for b, _ in T.find(n["photo"], "label", 2)]
        if labels:                          # second ruler: a label is 26 cm wide
            far = T.depth(n["photo"])
            scale = float(np.median([T.from_label(b, n["photo"].height / 2 / np.tan(np.radians(20))) / far(b) for b in labels]))
            if abs(scale - 1) > .1:
                tell(n, f"critic   the labels say: everything is {scale:.2f} times as far away")
            count *= scale
        facts.append(f"The distance is {count:.1f} metres.")
    elif tool == "light":
        facts.append("The dark part of the photo is brighter now.")
    return {"facts": facts, "problem": problem, "count": count, "tries": n["tries"] + 1, "diary": tell(n, f"critic   {problem or 'fine: ' + (facts[-1] if facts else '')}")}


def zoom_and_retry(n):
    """Go closer. Or, when it's dark, take the lamp."""
    if "dark" in n["problem"]:
        return {"photo": T.light(n["photo"]), "lamp": True, "diary": tell(n, "retry    with the lamp")}
    return {"zoom": n["zoom"] + 1, "diary": tell(n, f"retry    zoom {n['zoom'] + 1}")}


def tool_or_answer(n):
    """The arrow behind the thinking."""
    return "answer" if n["tool"] == "done" else "perceive"


def what_next(n):
    """The arrow behind the critic."""
    if n["problem"]:
        return "zoom" if n["tries"] < MOST else "answer"
    return "think"


def answer(n):
    text = " ".join(n.get("facts", [])) if not n.get("problem") else f"I'm not sure: {n['problem']}."
    return {"diary": tell(n, f"answer   {text}")}


def build():
    """The graph: boxes and arrows."""
    graph = StateGraph(Notebook)
    graph.add_node("think", think)
    graph.add_node("perceive", perceive)
    graph.add_node("critic", critic)
    graph.add_node("zoom", zoom_and_retry)
    graph.add_node("answer", answer)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", tool_or_answer)
    graph.add_edge("perceive", "critic")
    graph.add_conditional_edges("critic", what_next)
    graph.add_edge("zoom", "perceive")
    graph.add_edge("answer", END)
    return graph.compile()


START_TIME = time.time()


def main(name, question):
    photo = Image.open(name).convert("RGB")
    n = build().invoke({"question": question, "photo": photo, "facts": []}, {"recursion_limit": 40})
    marked = n["photo"].copy()
    pen = ImageDraw.Draw(marked)
    for box, _ in n.get("found", []):
        pen.rectangle(box, outline=(92, 224, 160), width=max(2, photo.width // 500))
    if n.get("target"):
        pen.rectangle(n["target"], outline=(255, 211, 77), width=max(3, photo.width // 250))
    marked.save("evidence.jpg", quality=92)
    json.dump(n["diary"], open("diary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
