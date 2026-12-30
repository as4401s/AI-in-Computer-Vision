# AI in Computer Vision 40: Generative Image Foundations: Latent Diffusion, DiT and Flow Matching

Code for the fortieth video of the course. Why did today's image models move to straight-line paths and transformers?

We build a small text-to-image model, from the first to the last step. It learns from 963 butterflies of a museum and 2,400 blood cells, and it runs without a graphics card.

## What the video covers
The encoder and the decoder of a VAE, the losses (pixels, perceptual, patch-GAN, KL), a walk through the latent space, latent diffusion, the curved way of DDPM against the straight line of flow matching, the training step in Python, why the lines cross and why we still need some steps, logit-normal times, the Diffusion Transformer with tokens and adaLN-Zero, the published numbers of DiT, the text encoder, classifier-free guidance, how many steps we need, invented blood cells, a robot, where it fails, and a photo that the network learned by heart.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/vae.py` | The encoder, the decoder, the KL loss, the perceptual loss and the patch-GAN. Prints the shapes. |
| `code/flow.py` | Flow matching in four small functions: `path`, `loss`, `guided`, `paint`. |
| `code/dit.py` | The Diffusion Transformer with adaLN-Zero. Prints the shape after every block. |
| `code/text.py` | The text encoder (the text half of CLIP). The sentences that we need are already in `data/text.npz`. |
| `code/pictures.py` | Loads the pictures and their sentences. |
| `code/paint.py` | **A sentence becomes a picture.** Also compares the number of steps and the guidance. |
| `code/nearest.py` | Did the network invent the butterfly, or did it learn a photo by heart? |
| `code/compare_vae.py` | Only pixels, or all losses? |
| `code/straight.py` | Curved or straight? Two small networks learn points on a smiling face. |
| `code/speed.py` | The same transformer on the pixels and in the latent space. |
| `code/train_vae.py`, `code/train_dit.py` | Train both networks yourself. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. The trained networks are in `data/out`, so you can paint at once.

```
pip install -r ../../requirements.txt
python worked_examples.py
python vae.py
python dit.py
python paint.py "a blue and black butterfly"
python paint.py "a blood cell, eosinophil"
python paint.py steps
python paint.py guidance
python nearest.py
python compare_vae.py
python speed.py
python straight.py                    # three to four minutes

python train_vae.py full 4000         # about one hour without a graphics card
python train_dit.py 8000              # about one hour without a graphics card
```

Sentences that work: `a <colour> butterfly` or `a <colour> and <colour> butterfly` with black, white, brown, red, orange, yellow, green and blue, and `a blood cell, <kind>` with basophil, eosinophil, erythroblast, immature granulocyte, lymphocyte, monocyte, neutrophil and platelet. For another sentence, call `python text.py "your sentence"` first. This loads CLIP (600 MB).

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. The latent: 128 x 128 x 3 = 49,152 numbers become 16 x 16 x 4 = 1,024: 48 times fewer
   Stable Diffusion: 512 x 512 x 3 = 786,432 become 64 x 64 x 4 = 16,384: 48 times fewer
2. The KL loss of one latent number: 0.5 * (middle^2 + spread^2 - 1 - ln(spread^2))
   middle 0, spread 1: 0.00      middle 2, spread 1: 2.00
3. The straight line: x_t = (1 - t) * noise + t * picture
   noise -0.6, picture 0.4, t = 0.25: 0.75 * (-0.6) + 0.25 * 0.4 = -0.35
   the way: picture - noise = 1.0
   from there, the rest of the way: -0.35 + 0.75 * 1.0 = 0.4, the picture
4. Pause and try: noise 1, picture 0, t = 0.5
   x = 0.5, the way = -1
5. Three pixels, the loss: way [1, -0.5, 0.2], the network says [0.8, -0.5, 0.4]
   squares [0.04 0.   0.04] mean 0.027
6. Guidance: without text 0.2, with the text 0.5, guidance 3
   0.2 + 3 * (0.5 - 0.2) = 1.1
7. adaLN-Zero, for one number of a token: x = 0.5, shift 0.1, scale 0.2
   0.5 * (1 + 0.2) + 0.1 = 0.7
   the block makes 2.0 of it. gate 0: 0.5 + 0 * 2.0 = 0.5      gate 0.3: 0.5 + 0.3 * 2.0 = 1.1
8. Tokens: a patch of 2 x 2 in a latent of 16 x 16: 64 tokens. On the pixels, 128 x 128: 4,096 tokens
   every token looks at every token: 4,096 against 16,777,216 pairs, 4,096 times as many
9. Logit-normal: how often is t between 0.25 and 0.75? 73% (without it: 50%). Between 0 and 0.1? 1.4% (without it: 10%)
```

### `vae.py`
```
picture            (1, 3, 128, 128) = 49,152 numbers
latent             (1, 4, 16, 16) = 1,024 numbers, 48 times fewer
picture again      (1, 3, 128, 128)
patch-GAN          (1, 1, 16, 16) one answer for every patch
learned numbers: encoder 915,784, decoder 929,603, patch-GAN 167,137
```

### `dit.py`
```
the noisy latent                       (1, 4, 16, 16)
the text (from CLIP)                   (1, 512)
tokens                                 (1, 64, 256)
time + text                            (1, 256)
after block 1                          (1, 64, 256)
after block 2                          (1, 64, 256)
after block 3                          (1, 64, 256)
after block 4                          (1, 64, 256)
after block 5                          (1, 64, 256)
after block 6                          (1, 64, 256)
the direction, as large as the latent  (1, 4, 16, 16)
learned numbers: 7,520,784. Before the training, every answer is zero: 0.0
```

### `straight.py`
```
the mean way to the face, in the middle a point has the size 0.02:
steps               1       2       4       8      16      50
curved          1.850   0.337   0.139   0.103   0.063   0.049
straight        0.436   0.174   0.072   0.030   0.020   0.014
```

### `nearest.py`
The numbers are the mean difference of two pictures, from 0 to 255. There was only one red butterfly in the training, and the network learned it by heart. There were ten blue and black ones, and there it paints new ones.
```
two real butterflies: the nearest other photo is 16.3 away (in the middle)
a red butterfly                    1 photos in the training   nearest photo  10.2 away   the eight new ones   8.2 from each other
a blue and black butterfly        10 photos in the training   nearest photo  19.8 away   the eight new ones  41.0 from each other
an orange butterfly               22 photos in the training   nearest photo  13.1 away   the eight new ones  20.1 from each other
```

### `compare_vae.py`
With only the pixels, every pixel is a little closer to the real one, but the fine lines are gone.
```
real         fine lines 7.50
pixels       fine lines 4.62   mistake of the pixels 5.75 of 255
full         fine lines 6.83   mistake of the pixels 6.36 of 255
```

### `speed.py`
```
on the pixels        4,096 tokens     665.1 milliseconds for one step
in the latent space     64 tokens       3.8 milliseconds for one step
174 times faster
```

### `paint.py steps`
```
 1 steps: 0.1 seconds for 8 pictures
 2 steps: 0.2 seconds for 8 pictures
 4 steps: 0.2 seconds for 8 pictures
 8 steps: 0.3 seconds for 8 pictures
16 steps: 0.6 seconds for 8 pictures
50 steps: 1.6 seconds for 8 pictures
```

### `text.py`
```
75 sentences, 512 numbers for each: a black butterfly | a white butterfly | a brown butterfly ...
how similar to 'a blue butterfly' (1 = the same): a black and blue butterfly 0.93, a yellow butterfly 0.80, a blood cell, lymphocyte 0.61
```

## Papers
- Rombach and others, *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022, arXiv 2112.10752
- Peebles and Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023, arXiv 2212.09748
- Lipman and others, *Flow Matching for Generative Modeling*, ICLR 2023, arXiv 2210.02747
- Liu, Gong and Liu, *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, ICLR 2023, arXiv 2209.03003
- Esser and others, *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (Stable Diffusion 3), 2024, arXiv 2403.03206
- Ho and Salimans, *Classifier-Free Diffusion Guidance*, 2022, arXiv 2207.12598
- Radford and others, *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021, arXiv 2103.00020
- Black and others, *π0: A Vision-Language-Action Flow Model for General Robot Control*, 2024, arXiv 2410.24164
- Ktena and others, *Generative models improve fairness of medical classifiers under distribution shifts*, Nature Medicine 2024, doi 10.1038/s41591-024-02838-6
- Bluethgen and others, *A vision-language foundation model for the generation of realistic chest X-ray images*, Nature Biomedical Engineering, doi 10.1038/s41551-024-01246-y

The invented blood cells are only for learning how such a model works. They are not made for any medical use.
