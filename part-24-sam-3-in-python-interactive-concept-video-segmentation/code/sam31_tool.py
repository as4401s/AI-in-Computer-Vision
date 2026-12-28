"""The same tool with the real SAM 3.1: a word, some clicks, and the masks follow through the film.

SHOWN, NOT RUN BY US. SAM 3.1 has about 850 million parameters and needs a strong graphics card (CUDA).
Before the first run, you have to accept the SAM License of Meta on the page of the model. Read it first.

What it needs:   Python 3.12, a graphics card, and the code of Meta: pip install git+https://github.com/facebookresearch/sam3.git
How to run:      python sam31_tool.py film.mp4 forklift

The calls follow the example notebook of Meta for SAM 3.1 (read on 28 December 2026).
"""
import sys

import cv2
import torch


def ask(tool, kind, **more):
    """Every wish to the tool is a small dictionary: what do you want, and for which film?"""
    return tool.handle_request(request=dict(type=kind, **more))


def main(film, word):
    from sam3.model_builder import build_sam3_predictor

    video = cv2.VideoCapture(film)
    wide, high = video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)

    tool = build_sam3_predictor(version="sam3.1")                             # 16 things share one bucket
    film_id = ask(tool, "start_session", resource_path=film)["session_id"]    # it opens the film
    first = ask(tool, "add_prompt", session_id=film_id, frame_index=0, text=word)["outputs"]

    number = int(first["out_obj_ids"][0])                                     # the first thing that it found
    clicks = torch.tensor([[900 / wide, 300 / high], [860 / wide, 300 / high]])                  # between 0 and 1
    signs = torch.tensor([1, 0], dtype=torch.int32)                                              # plus, minus
    ask(tool, "add_prompt", session_id=film_id, frame_index=0, obj_id=number,
        points=clicks, point_labels=signs)                                    # the clicks correct one thing

    follow = dict(type="propagate_in_video", session_id=film_id)
    for out in tool.handle_stream_request(request=follow):
        masks = out["outputs"]["out_binary_masks"]                            # one mask per thing, picture after picture
        print(out["frame_index"], len(masks), "things")
    ask(tool, "close_session", session_id=film_id)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
