"""generate_video.py : makes a film of 16 pictures out of noise, with AnimateDiff-Lightning and Stable Diffusion 1.5.

  python generate_video.py "a hot air balloon floating over a green valley, morning light, photo, realistic" 1
  python generate_video.py "a hot air balloon floating over a green valley, morning light, photo, realistic" 1 --no-time

The last word is the number of the noise. With --no-time, all the layers that look along the time are switched off.
What it needs:   torch, diffusers, transformers, safetensors, numpy, pillow, and about 7 GB of memory
                 It downloads Stable Diffusion 1.5 and the time layers one time (3 GB, licence: CreativeML OpenRAIL-M)
What to expect:  four steps, about three to six minutes without a graphics card. The film is in data/out
"""
import gc
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, MotionAdapter, UNet2DConditionModel, UNetMotionModel
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPTextModel, CLIPTokenizer

OUT = Path(__file__).resolve().parent.parent / "data/out"
SD, TIME = "stable-diffusion-v1-5/stable-diffusion-v1-5", ("ByteDance/AnimateDiff-Lightning", "animatediff_lightning_4step_diffusers.safetensors")
HALF, FRAMES = torch.bfloat16, 16


def read_words(sentence):
    words = CLIPTokenizer.from_pretrained(SD, subfolder="tokenizer")(sentence, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    return CLIPTextModel.from_pretrained(SD, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float32)(words)[0].to(HALF)


def network(with_time=True):
    """Stable Diffusion looks at every picture alone. The new layers look along the time, at one place in all the pictures"""
    space = UNet2DConditionModel.from_pretrained(SD, subfolder="unet", variant="fp16", torch_dtype=HALF)
    torch.set_default_dtype(HALF)
    time_layers = MotionAdapter()
    time_layers.load_state_dict(load_file(hf_hub_download(*TIME)))
    net = UNetMotionModel.from_unet2d(space, time_layers).eval()
    torch.set_default_dtype(torch.float32)
    print(f"{sum(p.numel() for p in space.parameters()) / 1e6:.0f} million numbers for the space, {sum(p.numel() for p in time_layers.parameters()) / 1e6:.0f} million for the time")
    if not with_time:
        for m in net.modules():
            if m.__class__.__name__ == "AnimateDiffTransformer3D":
                m.forward = lambda hidden_states, *a, **k: hidden_states           # what goes in comes out, nothing is mixed
    return net


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    sentence, seed, with_time = sys.argv[1], int(sys.argv[2]), "--no-time" not in sys.argv
    words = read_words(sentence).repeat_interleave(FRAMES, 0)
    net = network(with_time)
    steps = EulerDiscreteScheduler.from_pretrained(SD, subfolder="scheduler", timestep_spacing="trailing", beta_schedule="linear")
    steps.set_timesteps(4)
    z = torch.randn(1, 4, FRAMES, 64, 64, generator=torch.Generator().manual_seed(seed)) * steps.init_noise_sigma      # the block of noise
    for t in steps.timesteps:
        noise = net(steps.scale_model_input(z, t).to(HALF), t, encoder_hidden_states=words).sample.float()
        z = steps.step(noise, t, z).prev_sample                                    # take a part of the noise away, in all the pictures at once
        print("step done:", int(t), flush=True)
    del net
    gc.collect()
    decoder = AutoencoderKL.from_pretrained(SD, subfolder="vae", variant="fp16", torch_dtype=torch.float32)
    film = [((decoder.decode(z[:, :, i] / decoder.config.scaling_factor).sample[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).byte().numpy() for i in range(FRAMES)]
    OUT.mkdir(parents=True, exist_ok=True)
    name = OUT / f"film_{seed}{'' if with_time else '_no_time'}.gif"
    Image.fromarray(film[0]).save(name, save_all=True, append_images=[Image.fromarray(f) for f in film[1:]], duration=150, loop=0)
    print("the film is in", name.name)
