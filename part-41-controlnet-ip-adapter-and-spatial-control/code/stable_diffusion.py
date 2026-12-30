"""stable_diffusion.py : the same two helpers for a large painter, Stable Diffusion 1.5.

  python stable_diffusion.py drawing ../data/mug.png "photo of a red mug on a wooden table, morning light"
  python stable_diffusion.py example ../data/cat.png ../data/chelsea.jpg "photo of a tabby cat on a wooden table"
  python stable_diffusion.py simulator "photo of a wooden kitchen table, sunny morning, window light"

  drawing      ControlNet for line drawings (scribble): our drawing says where
  example      ControlNet and IP-Adapter together: the drawing says where, the example picture says how
  simulator    two ControlNets together: depth and edges come from our small simulator. And every thing gets its own words, only inside of its mask.

What it needs:   torch, diffusers, transformers, pillow, opencv-python. At the first start it loads 2 to 6 GB from Hugging Face.
What to expect:  one picture (768 x 448), about one to three minutes without a graphics card. With a graphics card, a few seconds.

The licences: Stable Diffusion 1.5 and the ControlNets have the CreativeML OpenRAIL-M licence, the IP-Adapter has the Apache License 2.0.
"""
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import ControlNetModel, DPMSolverMultistepScheduler, StableDiffusionControlNetPipeline
from PIL import Image

from pictures import DATA

PAINTER = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LINES, DEPTH = "lllyasviel/control_v11p_sd15_scribble", "lllyasviel/control_v11f1p_sd15_depth"
EXAMPLES = "h94/IP-Adapter"
SIZE = dict(width=768, height=448)
NOT = "painting, drawing, illustration, blurry, text, watermark, logo, people, deformed, low quality"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUMBERS = torch.float16 if DEVICE == "cuda" else torch.bfloat16          # small numbers need half of the memory. Very slow on your computer? Take torch.float32.

# The things of the simulator: the colour of the mask (red, green, blue), our words, and what we do not want there.
THINGS = {
    "mug": ((255, 107, 94), "a bright red mug, red enamel, solid red outside, photo", "white, black, blue"),
    "bowl": ((52, 213, 255), "a white porcelain bowl, plain white, photo", "dark, black, red, brown"),
    "banana": ((255, 210, 63), "a bright yellow banana, ripe fresh fruit, photo", "dark, black, brown, red, purple, rotten"),
    "jug": ((91, 140, 255), "a blue plastic jug, photo", "red, white"),
    "box": ((92, 224, 160), "a brown cardboard box, photo", "red, plastic, metal"),
}


def load(*helpers):
    """The painter and its ControlNets."""
    nets = [ControlNetModel.from_pretrained(h, torch_dtype=NUMBERS, variant="fp16") for h in helpers]
    pipe = StableDiffusionControlNetPipeline.from_pretrained(PAINTER, controlnet=nets, torch_dtype=NUMBERS, variant="fp16", safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)      # good pictures after 20 steps
    return pipe.to(DEVICE)


def white_on_black(path):
    """The ControlNet for drawings wants white lines on black. Our drawings are black on white."""
    x = Image.open(path).convert("L").resize((SIZE["width"], SIZE["height"]), Image.LANCZOS)
    return Image.fromarray(255 - np.asarray(x)).convert("RGB")


class WordsPerPlace:
    """Cross-attention with a mask: every place of the picture listens only to its own sentence.

    The sentences stand one after the other, 77 tokens each. `places` holds one mask for every sentence.
    """
    def __init__(self, places, height, width):
        self.places, self.height, self.width, self.ready = places.float(), height // 8, width // 8, {}

    def mask(self, tokens, like):
        if tokens not in self.ready:
            smaller = round((self.height * self.width / tokens) ** .5)               # the U-Net looks at the picture in several sizes
            size = -(-self.height // smaller), -(-self.width // smaller)
            m = F.interpolate(self.places[None], size, mode="area")[0]
            m = (m > .45) | (m >= m.amax(0, keepdim=True))
            m = m.flatten(1).T.repeat_interleave(77, 1)                              # for every place: which of the words may it hear?
            self.ready[tokens] = torch.zeros(m.shape).masked_fill(~m, -1e4)
        return self.ready[tokens].to(like)

    def __call__(self, attention, x, encoder_hidden_states=None, attention_mask=None, temb=None, *_, **__):
        words = x if encoder_hidden_states is None else encoder_hidden_states
        split = lambda y: y.reshape(len(x), -1, attention.heads, y.shape[-1] // attention.heads).transpose(1, 2)
        q, k, v = split(attention.to_q(x)), split(attention.to_k(words)), split(attention.to_v(words))
        m = self.mask(x.shape[1], q) if encoder_hidden_states is not None and words.shape[1] > 77 else None
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=m).transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        return attention.to_out[1](attention.to_out[0](z))


def masks():
    """One mask for the background, and one for every thing, slightly larger than the thing."""
    m = np.asarray(Image.open(DATA / "sim_masks.png").convert("RGB").resize((SIZE["width"], SIZE["height"]), Image.NEAREST)).astype(int)
    things = [(np.abs(m - np.array(colour)).sum(2) < 60).astype(np.uint8) for colour, _, _ in THINGS.values()]
    back = 1 - np.clip(sum(things), 0, 1)
    return torch.from_numpy(np.stack([back] + [cv2.dilate(t, np.ones((9, 9), np.uint8)) for t in things]))


def tokens(pipe, sentences):
    ids = pipe.tokenizer(sentences, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    return pipe.text_encoder(ids.to(DEVICE))[0]


def picture_of(name):
    return Image.open(DATA / name).convert("RGB").resize((SIZE["width"], SIZE["height"]), Image.LANCZOS)


def drawing(path, words, seed=1):
    """The drawing says where."""
    pipe = load(LINES)
    return pipe(words, image=[white_on_black(path)], negative_prompt=NOT, num_inference_steps=20, guidance_scale=7., generator=torch.Generator().manual_seed(seed), **SIZE).images[0]


def example(path, photo, words, seed=7, how_much=.9):
    """The drawing says where, and the example picture says how."""
    pipe = load(LINES)
    pipe.load_ip_adapter(EXAMPLES, subfolder="models", weight_name="ip-adapter_sd15.safetensors")
    pipe.set_ip_adapter_scale(how_much)
    return pipe(words, image=[white_on_black(path)], ip_adapter_image=Image.open(photo).convert("RGB"), controlnet_conditioning_scale=[.9],
                negative_prompt=NOT, num_inference_steps=20, guidance_scale=7., generator=torch.Generator().manual_seed(seed), **SIZE).images[0]


def simulator(rooms, pipe=None, seed=2, depth=.8, edges=.6):
    """One scene of the simulator, and one new picture for every sentence. Depth and edges say where, and every mask has its own words."""
    pipe = pipe or load(DEPTH, LINES)
    with torch.no_grad():
        avoid = tokens(pipe, [NOT] + [n + ", " + NOT for _, _, n in THINGS.values()])
        want = [tokens(pipe, [room + ", with things on it, sharp, realistic"] + [w for _, w, _ in THINGS.values()]) for room in rooms]
    pipe.unet.set_attn_processor(WordsPerPlace(masks(), SIZE["height"], SIZE["width"]))
    hears_all = pipe.controlnet.forward

    def hears_the_first(x, t, encoder_hidden_states, *rest, **more):
        """The ControlNets only need the sentence about the room, the first 77 tokens."""
        return hears_all(x, t, encoder_hidden_states[:, :77], *rest, **more)

    pipe.controlnet.forward = hears_the_first
    return [pipe(prompt_embeds=w.reshape(1, -1, w.shape[-1]), negative_prompt_embeds=avoid.reshape(1, -1, w.shape[-1]), image=[picture_of("sim_depth.png"), picture_of("sim_edges.png")],
                 controlnet_conditioning_scale=[depth, edges], num_inference_steps=20, guidance_scale=8., generator=torch.Generator().manual_seed(seed), **SIZE).images[0] for w in want]


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    picture = dict(drawing=drawing, example=example, simulator=lambda *rooms: simulator(rooms)[0])[what](*rest)
    picture.save(DATA / "out" / f"sd_{what}.png")
    print(f"data/out/sd_{what}.png")
