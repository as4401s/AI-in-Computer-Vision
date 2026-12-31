"""The examples: pictures of parcels, and conversations about them with boxes, points and yes or no.

One line of data/parcels.json is one picture: its file, the kind of damage, and the boxes of the damage, the address label and the
red sticker (from 0 to 1, or nothing). From this we make a conversation with three to five questions, a new one every time:

  Inspect this parcel. Answer with JSON: the damage and its box.     {"damage": "hole", "box": [59, 53, 70, 64]}
  Find the red sticker. Answer with JSON: its box.                   {"box": [21, 35, 33, 49]}
  Point to the address label.                                        {"point": [43, 47]}
  Is there a wet spot in the picture?                                No.

How to run it:   python parcels.py        shows a few conversations, and which tokens the model has to learn
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
KINDS = ["none", "crushed corner", "hole", "wet spot"]
THINGS = KINDS[1:] + ["address label", "red sticker"]

INSPECT = "Inspect this parcel. Answer with JSON: the damage and its box."
FIND = "Find the {}. Answer with JSON: its box."
POINT = "Point to the {}."
ASK = "Is there a {} in the picture?"
FIND_CELL = "Find the white blood cell. Answer with JSON: its box."

# SmolVLM: one picture is 64 tokens, between two marks
PICTURE = "<fake_token_around_image><global-img>" + "<image>" * 64 + "<fake_token_around_image>"
END = "<end_of_utterance>"


def load(split=None, name="parcels"):
    """All examples, or only the ones for training ("train") or for the test ("test")."""
    with open(os.path.join(DATA, name + ".json")) as f:
        return [d for d in json.load(f) if split in (None, d["split"])]


def whole(box):
    """0 to 1 becomes whole numbers from 0 to 99. Short numbers are easy to write, and they fit every size of picture."""
    return [int(min(99, max(0, round(v * 100)))) for v in box]


def report(d):
    """The right answer to INSPECT."""
    return json.dumps({"damage": KINDS[d["kind"]], "box": whole(d["damage"])}) if d["kind"] else json.dumps({"damage": "none"})


def is_there(d, thing):
    """Is this thing in the picture?"""
    if thing in KINDS:
        return KINDS[d["kind"]] == thing
    return bool(d.get("label" if thing == "address label" else "sticker"))


def conversation(d, rng):
    """A list of (question, answer) about one picture: first the damage, and then two or more other questions.
    Half of the yes or no questions have the answer no, so the model also learns to say no."""
    more = [(FIND.format(name), json.dumps({"box": whole(d[key])})) for key, name in (("label", "address label"), ("sticker", "red sticker")) if d.get(key)]
    key, name = rng.choice([("label", "address label"), ("sticker", "red sticker")])
    box = d.get(key)
    more.append((POINT.format(name), json.dumps({"point": whole([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])}) if box else "There is none."))
    have = [x for x in THINGS if is_there(d, x)]
    not_there = [x for x in THINGS if x not in have]
    asked = rng.choice(have if have and rng.random() < .5 else not_there)
    more.append((ASK.format(asked), "Yes." if asked in have else "No."))
    return [(INSPECT, report(d))] + rng.sample(more, rng.randint(2, len(more)))


def first_conversation(d, rng):
    """Our first try: only one more question about a place. With this, the model learned the words, but not where to look."""
    key, name = rng.choice([("label", "address label"), ("sticker", "red sticker")])
    box, have = d.get(key), [x for x in THINGS if is_there(d, x)]
    asked = rng.choice(have if have and rng.random() < .5 else [x for x in THINGS if x not in have])
    more = [(POINT.format(name), json.dumps({"point": whole([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])}) if box else "There is none."),
            (ASK.format(asked), "Yes." if asked in have else "No.")]
    rng.shuffle(more)
    return [(INSPECT, report(d))] + more


def mirror(d):
    """The same parcel in a mirror: every box has to change its sides, too."""
    turn = lambda b: b and [1 - b[2], b[1], 1 - b[0], b[3]]
    return dict(d, damage=turn(d["damage"]), label=turn(d["label"]), sticker=turn(d["sticker"]))


def start(question):
    return f"<|im_start|>User:{PICTURE}{question}{END}\nAssistant:"


def encode(tokenizer, turns):
    """Tokens of the conversation, and what the model has to learn: only the answers. -100 means "do not count this one"."""
    tokens, learn = [], []
    for k, (question, answer) in enumerate(turns):
        before = start(question) if k == 0 else f"\nUser:{question}{END}\nAssistant:"
        q = tokenizer(before, add_special_tokens=False)["input_ids"]
        a = tokenizer(" " + answer + END, add_special_tokens=False)["input_ids"]
        tokens += q + a
        learn += [-100] * len(q) + a
    return tokens, learn


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok, train, rng = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct"), load("train"), random.Random(1)
    count = [sum(d["kind"] == k for d in load()) for k in range(4)]
    print(len(train), "pictures for training,", len(load("test")), "for the test.  ", dict(zip(KINDS, count)))
    for d in rng.sample(train, 3):
        turns = conversation(d, rng)
        ids, learn = encode(tok, turns)
        print("\n" + d["file"])
        for q, a in turns:
            print("   ", q, "\n        ->", a)
        print(f"    {len(ids)} tokens, {ids.count(tok.convert_tokens_to_ids('<image>'))} for the picture, {sum(v != -100 for v in learn)} count in the loss")
