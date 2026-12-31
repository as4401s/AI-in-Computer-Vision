"""Find the right page by looking at it: visual search with many small vectors per page (ColPali style).

The model is ColModernVBERT (MIT licence, 250 million numbers), a small relative of ColPali. No OCR, and no text extraction.
Every page becomes 1,149 vectors, about one for every small piece of the page. Every token of the question becomes a vector, too.
Then every token looks for the piece that fits best (that's the max), and all these best values are added (that's the sum): MaxSim.

What it needs:   torch, sentence-transformers (6 or newer), pillow, pypdfium2. The first run downloads 1 GB.
The manual:      Applications Manual for the Revised NIOSH Lifting Equation (public domain),
                 https://stacks.cdc.gov/view/cdc/110725/cdc_110725_DS1.pdf      any other PDF works, too
How to run it:   python page_search.py index manual.pdf                 once. About 10 to 20 seconds per page without a graphics card
                 python page_search.py ask "a man loads bags into a machine"
                 python page_search.py test                             our 30 questions about the manual
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import MultiVectorEncoder

NAME = "ModernVBERT/colmodernvbert-merged"
INDEX = "index.pt"


def pages_of(pdf, wide=1020):
    """Every page of the PDF as a picture."""
    import pypdfium2
    for page in pypdfium2.PdfDocument(pdf):
        yield page.render(scale=wide / page.get_width()).to_pil().convert("RGB")


def maxsim(question, page):
    """The whole idea: every token takes its best piece of the page, and then we add up."""
    table = question @ page.T                  # one row for every token, one column for every piece
    best = table.max(dim=1).values             # the best piece for every token
    return best.sum().item()


def one_vector(question, page):
    """The old way, for comparison: the whole question and the whole page become one vector each, their mean."""
    q, p = question.mean(0), page.mean(0)
    return (q @ p / q.norm() / p.norm()).item()


def ndcg5(order, right):
    """1 if the right page is on place 1, 0.63 on place 2, 0.5 on place 3, ... and 0 behind place 5."""
    for place, page in enumerate(order[:5], 1):
        if page in right:
            return 1 / np.log2(place + 1)
    return 0.0


def test(model, vectors):
    """30 questions. Half of them use words from the page, the other half describe what you can only see."""
    for group, questions in json.loads((Path(__file__).parent / "questions.json").read_text()).items():
        for name, how in (("one vector per page", one_vector), ("MaxSim", maxsim)):
            places = []
            for text, right in questions:
                q = torch.as_tensor(model.encode_query([text])[0]).float()
                places.append((np.argsort([how(q, v) for v in vectors])[::-1] + 1, right))
            first = sum(order[0] in right for order, right in places)
            print(f"{group:28s} {name:22s} right page on place 1: {first:2d} of {len(places)}   nDCG@5 {np.mean([ndcg5(o, r) for o, r in places]):.2f}")


if __name__ == "__main__":
    model = MultiVectorEncoder(NAME, device="cpu")
    if sys.argv[1] == "index":
        vectors = [torch.as_tensor(model.encode_document([p])[0]).half() for p in pages_of(sys.argv[2])]
        torch.save(vectors, INDEX)
        print(len(vectors), "pages. The first page has", tuple(vectors[0].shape), "numbers")
    else:
        vectors = [v.float() for v in torch.load(INDEX)]
        if sys.argv[1] == "test":
            test(model, vectors)
        else:
            q = torch.as_tensor(model.encode_query([sys.argv[2]])[0]).float()
            scores = [maxsim(q, v) for v in vectors]
            for i in np.argsort(scores)[::-1][:5]:
                print(f"page {i + 1:3d}   score {scores[i]:.2f}")
