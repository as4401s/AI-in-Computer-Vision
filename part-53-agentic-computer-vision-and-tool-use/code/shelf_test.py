"""
Ten shelves, thirty questions: one look, tools without a critic, and the whole agent   (Video 53)

What it does:  for every shelf photo we ask three questions. How many parcels? Where is this parcel? How far away is it?
               Then we compare three ways to answer: one look of the talker, every tool used once, and the agent with its critic.
What it needs: everything that agent.py needs, and a folder with shelf photos (test000.jpg) and their truth (test000.json).
Run:           python shelf_test.py FOLDER 0 10
What you see:  for every way, how many of the answers are right. Without a graphics card, this takes about half an hour.
"""
import contextlib
import io
import json
import re
import sys
import time

from PIL import Image

import agent as A
import tools as T


def remember(read, known={}):
    """The same label in the same photo is read only once. That saves a lot of time, and changes no answer."""
    def fast(photo, box):
        key = (known.get("shelf"), photo.size, *[round(v) for v in box])
        if key not in known:
            known[key] = read(photo, box)
        return known[key]
    fast.known = known
    return fast


def number_in(text):
    found = re.findall(r"\d+(?:\.\d+)?", text.replace(",", "."))
    return float(found[0]) if found else -1


def right(truth, count, place, metres):
    """1: right. 0: wrong. None: it has said "I'm not sure", or it has found nothing. A distance may be wrong by 10 percent."""
    return [None if count < 0 else int(count == truth["count"]), None if not place else int(place == truth["place"]),
            None if metres < 0 else int(abs(metres / truth["metres"] - 1) <= .1)]


def one_look(photo, number):
    small = T.smaller(photo)
    return (number_in(T.ask("How many parcels are on this shelf? Answer with one number.", small, 10)),
            T.ask(f"At which place is the parcel with the number {number[:4]} {number[4:]}? The places have yellow signs, like B3. Answer with the sign only.", small, 8)[:2],
            number_in(T.ask(f"How far away from the camera is the parcel with the number {number[:4]} {number[4:]}, in metres? Answer with one number.", small, 8)))


def tools_once(photo, number):
    """The same tools, but nobody checks: count once, read the small photo once, believe the depth network."""
    count, place, metres = len(T.find(photo, "parcel", 1)), "", -1
    small, k = T.smaller(photo), T.SMALL / photo.width
    for box, _ in T.find(photo, "label", 2):
        if T.read_number(small, [v * k for v in box]) == number:
            place, metres = T.read_place(photo, box), T.depth(photo)(box)
            break
    return count, place, metres


def whole_agent(photo, number):
    graph = A.build()
    with contextlib.redirect_stdout(io.StringIO()) as out:
        n1 = graph.invoke({"question": "How many parcels are on this shelf?", "photo": photo, "facts": []}, {"recursion_limit": 40})
        n2 = graph.invoke({"question": f"Where is parcel {number[:4]} {number[4:]}, and how far away is it?", "photo": photo, "facts": []}, {"recursion_limit": 40})
    facts1, facts2 = " ".join(n1.get("facts", [])), " ".join(n2.get("facts", []))
    place = re.search(r"at place (\w\d)", facts2)
    metres = re.search(r"([\d.]+) metres", facts2)
    return number_in(facts1), place[1] if place else "", float(metres[1]) if metres else -1, out.getvalue()


def main(folder, first, last):
    T.read_number = remember(T.read_number)
    table = {"one look": [], "tools, once": [], "agent": []}
    for i in range(first, last):
        T.read_number.known["shelf"] = i
        photo = Image.open(f"{folder}/test{i:03d}.jpg").convert("RGB")
        t = json.load(open(f"{folder}/test{i:03d}.json"))
        truth = {"count": len(t["truth"]), "place": t["ask"]["place"], "metres": t["ask"]["z"]}
        number, t0, line, log = t["ask"]["n"], time.time(), [], ""
        for name, way in (("one look", one_look), ("tools, once", tools_once), ("agent", whole_agent)):
            out = way(photo, number)
            table[name].append(right(truth, *out[:3]))
            line.append(f"{name}: {out[0]:.0f} {out[1] or '--'} {out[2]:.1f}")
            log = out[3] if len(out) > 3 else log
        print(f"shelf {i}: really {truth['count']} {truth['place']} {truth['metres']:.1f} | " + " | ".join(line) + f" | {time.time() - t0:.0f} s", flush=True)
        json.dump(table, open("shelf_test.json", "w"))
        open("shelf_log.txt", "a").write(f"\n== shelf {i}, {number}, really {truth}\n{log}")
    for name, rows in table.items():
        print(f"{name:12s}", ", ".join(f"{what}: {sum(r[k] == 1 for r in rows)} right, {sum(r[k] == 0 for r in rows)} wrong, {sum(r[k] is None for r in rows)} not sure"
                                       for k, what in enumerate(("count", "place", "distance"))))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
