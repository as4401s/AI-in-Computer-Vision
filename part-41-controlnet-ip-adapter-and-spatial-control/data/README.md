# Data

- `butterflies.tar.gz` (8 MB): **963 butterflies** of the Smithsonian Institution, National Museum of Natural History, **CC0**, from the set `huggan/smithsonian_butterflies_subset` on Hugging Face. 128 x 128 pixels, cut out, on white. The sentence, for example "a black and blue butterfly", comes from the colours that we measured. `pictures.py` unpacks it into `butterflies/`.
- `text.npz`: the sentences as 512 numbers each, calculated with CLIP ViT-B/32 from OpenAI (MIT License).
- `examples.npz`: every photo as 512 numbers, from the picture half of the same CLIP.
- `out/painter.pt`, `out/vae.pt`: the painter and the VAE from part 40. The painter also knows blood cells, from BloodMNIST by Yang and others, from the pictures of Acevedo and others, **CC BY 4.0**. The cells themselves are in part 40.
- `out/controlnet.pt`, `out/ip_adapter.pt`: our trained helpers, from `train_controlnet.py` and `train_ip.py`.
- `mug.png`, `boat.png`, `cat.png`: our own line drawings.
- `chelsea.jpg`: Chelsea the cat, photo by Stéfan van der Walt, **CC0**, from the examples of scikit-image.
- `sim_depth.png`, `sim_edges.png`, `sim_masks.png`: depth, edges and masks from our own small simulator. The mug, the bowl, the banana, the jug and the box are 3D scans from the YCB-Video data set, **MIT License**.
