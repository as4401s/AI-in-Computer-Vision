"""Where does the memory attention of SAM 2 look? One place on the car asks all notes in the memory bank.

What it needs:   the same as video_memory.py
What to expect:  how much each note counts, for one picture after the car was hidden; and the maps in data/results
"""
import numpy as np
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from clips import DATA, frames
from video_memory import NAME

torch.set_grad_enabled(False)
SEEN, ASK = [], []                                           # what we write down, and the places that we ask about


def attention(module, query, key, value, attention_mask=None, scaling=None, **_):
    """Normal attention. But for the places on the car, we also write down the weights."""
    if getattr(module, "kv_in_dim", 0) == 64 and ASK:        # 64 numbers: this is the look into the memory
        weights = (query[0, 0, ASK] @ key[0, 0].T * module.scaling).softmax(-1)
        SEEN.append(weights.mean(0).numpy())
    out = torch.nn.functional.scaled_dot_product_attention(query, key, value)
    return out.transpose(1, 2).contiguous(), None


if __name__ == "__main__":
    ALL_ATTENTION_FUNCTIONS.register("written_down", attention)
    model, processor = Sam2VideoModel.from_pretrained(NAME).eval(), Sam2VideoProcessor.from_pretrained(NAME)
    model.memory_attention.config._attn_implementation = "written_down"
    film, moment = frames("street", 7.8, 15.8, 10), 56       # 56: the car has just come back
    session = processor.init_video_session(video=[p[:, :, ::-1].copy() for p in film], dtype=torch.float32)
    processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=1, input_points=[[[[860., 380.]]]],
                                              input_labels=[[[1]]])
    old = np.unpackbits(np.load(DATA / "results/car.npz")["memory"], axis=-1)[moment]      # from video_memory.py
    y, x = np.where(old)
    where = {(int(b * 64 / 720), int(a * 64 / 1280)) for a, b in zip(x[::7], y[::7])}      # the car on the 64 x 64 map
    for i in range(moment + 1):
        if i == moment:
            ASK.extend(sorted(r * 64 + c for r, c in where))
        model(inference_session=session, frame_idx=i)
    total = np.mean(SEEN, 0)                                 # the mean over the four layers
    notes = total[:7 * 4096].reshape(7, 64, 64)              # the clicked picture, then the last six
    names = ["the click"] + [f"{(moment - k) / 10:.1f} s" for k in range(6, 0, -1)]
    for name, note in zip(names, notes):
        print(f"   note {name:10s} {100 * note.sum():5.1f} %")
    print(f"   short lists     {100 * total[7 * 4096:].sum():5.1f} %")
    np.savez_compressed(DATA / "results/looks.npz", notes=notes.astype(np.float32), moment=moment)
