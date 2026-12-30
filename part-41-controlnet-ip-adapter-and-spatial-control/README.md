# AI in Computer Vision 41: Spatially Controlled Synthesis: ControlNet, IP-Adapter and Depth or Mask Guidance

Code for the forty-first video of the course. How can a model that only knows words follow a line drawing?

We take the small painter from part 40, freeze it, and give it two helpers: a ControlNet that reads a line drawing, and an IP-Adapter that looks at an example picture. Everything runs without a graphics card. There is also a script for a large painter, Stable Diffusion 1.5.

## What the video covers
Why words are not enough for a place, why we do not simply train the painter again, the trainable copy and the zero convolutions of ControlNet, one training step by hand, drawings that the computer makes by itself, the training without words, how well a picture fits to a drawing, the strength of the helper, the IP-Adapter with its second cross-attention, both helpers together, depth maps, masks, a robot that learns in painted kitchens, how we check the masks, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/controlnet.py` | The frozen painter, the trainable copy, and the zero layers between them. |
| `code/ip_adapter.py` | Four tokens from an example picture, with new keys and new values. |
| `code/dit.py` | The painter from part 40, now with two ears for the helpers. |
| `code/paint.py` | **A drawing says where, words or an example say how.** Also for your own drawing. |
| `code/pictures.py` | Puts butterflies on white paper, and draws the lines around them. |
| `code/train_controlnet.py`, `code/train_ip.py` | Train both helpers yourself. |
| `code/flow.py`, `code/vae.py`, `code/text.py` | From part 40: flow matching, the VAE, and the saved sentences. |
| `code/depth_and_masks.ipynb` | **The notebook of this video:** one scene of our simulator, with depth, edges and masks, becomes many rooms. The pictures are already inside. |
| `code/stable_diffusion.py` | The same helpers for Stable Diffusion 1.5: a drawing, a drawing with an example, and our simulator with depth, edges and masks. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. The trained networks are in `data/out`, so you can paint at once.

```
pip install -r ../../requirements.txt
python worked_examples.py
python controlnet.py
python ip_adapter.py
python paint.py
python paint.py mine.png "a yellow butterfly"      # your own drawing, black lines on white paper
python paint.py shapes
python paint.py example
python paint.py both
python paint.py fit

python train_controlnet.py 5000       # about one hour without a graphics card
python train_ip.py 4000               # about 40 minutes without a graphics card

# the large painter, it loads 2 to 6 GB at the first start
python stable_diffusion.py drawing ../data/mug.png "photo of a red enamel mug on a wooden kitchen table, morning light, sharp"
python stable_diffusion.py example ../data/cat.png ../data/chelsea.jpg "photo of a tabby cat on a wooden table"
python stable_diffusion.py simulator "photo of a wooden kitchen table, sunny morning, window light"
```

Words that work for the small painter: `a <colour> butterfly` or `a <colour> and <colour> butterfly` with black, white, brown, red, orange, yellow, green and blue.

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. A weight of zero can learn
   the output is 0, the mistake is -1, and the slope is 2 x -1 x 2 = -4
   after one step the weight is 0.4, and the output is 0.8
2. The copy has to wait for one step
   with the weight 0.0, the copy gets the slope 2 x (output - wanted) x weight = 0.00
   with the weight 0.4, the copy gets the slope 2 x (output - wanted) x weight = -0.16
3. Pause and try: the helper says 1, and we want 2
   the slope is -4, so the weight becomes 0.4
4. Cross-attention: the picture asks, three words answer
   0.7 x 0.5 + 0.2 x 0.2 + 0.1 x 0.1 = 0.40
5. Decoupled cross-attention: the text, plus the example picture
   0.4 + 0.5 x 0.3 = 0.55
6. Pause and try
   0.2 + 0.5 x 0.6 = 0.5
7. How well does the picture fit to the drawing? The overlap, divided by everything together
   90 / (100 + 95 - 90) = 0.86
```

### `controlnet.py`
```
the painter: 7,520,784 numbers, frozen. The ControlNet: 4,162,176 numbers, they learn.
before the training, the ControlNet changes the picture by 0.0
but the zero layers can learn: the size of their gradient is 3.8876
and the copy itself has to wait for one step: 0.0
```

### `ip_adapter.py`
```
the painter: 7,520,784 numbers, frozen. The IP-Adapter: 1,312,256 numbers, they learn.
keys and values for block 1: (1, 4, 4, 64) = pictures, heads, tokens, numbers
with strength 0, the painter paints as before: 0.000000
```

### `paint.py fit`
```
without the helper   the overlap with the drawing: 0.36
with the helper      the overlap with the drawing: 0.85
```

### `train_controlnet.py 5000`
How well the pictures fit to 128 new drawings, after some steps. It happens within a few hundred steps, the paper calls it sudden convergence.
```
steps          0    120    240    320    640   5000
overlap     0.36   0.44   0.67   0.72   0.78   0.85
```

### `stable_diffusion.py simulator`
We painted four rooms from the same scene of the simulator, and measured with SAM 2.1 how well the painted things still fit to the masks of the simulator.
```
with depth alone:       0.94 (the mean of 20 things, from 0.90 to 0.98)
with depth and edges:   0.96 (the mean of 20 things, from 0.92 to 0.98)
```

## Honest notes
- The painter has only seen butterflies and blood cells. Without words and without a drawing, it paints one of both.
- The IP-Adapter gets 512 numbers for a picture. That is enough for colours and patterns, but not for every spot.
- For the painted rooms, `stable_diffusion.py` keeps it simple. In the video, the start noise also carries a little of the colours of the simulator, inside of the masks. This makes the colours safer.
- SAM 3 can find things from one word. Here we used SAM 2.1 with a box, because it is open without a sign-in.

## Papers
- Zhang, Rao and Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models* (ControlNet), ICCV 2023, arXiv 2302.05543
- Ye and others, *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models*, 2023, arXiv 2308.06721
- Rombach and others, *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022, arXiv 2112.10752
- Lin and others, *Depth Anything 3: Recovering the Visual Space from Any Views*, 2025, arXiv 2511.10647
- Ravi and others, *SAM 2: Segment Anything in Images and Videos*, 2024, arXiv 2408.00714
- NVIDIA, *Cosmos-Transfer1: Conditional World Generation with Adaptive Multimodal Control*, 2025, arXiv 2503.14492
- Yu and others, *Scaling Robot Learning with Semantically Imagined Experience* (ROSIE), RSS 2023, arXiv 2302.11550

The pictures and their licences are listed in `data/README.md`.
