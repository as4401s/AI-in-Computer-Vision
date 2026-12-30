# Data

- `pictures.tar.gz` (22 MB), 128 x 128 pixels. `pictures.py` unpacks it into `pictures/`.
  - **963 butterflies** of the Smithsonian Institution, National Museum of Natural History, **CC0**, from the set `huggan/smithsonian_butterflies_subset` on Hugging Face. The photos are cut out, on white, and made square. The sentence, for example "a black and blue butterfly", comes from the colours that we measured.
  - **2,400 blood cells** of eight kinds, 300 of every kind, from BloodMNIST (part of MedMNIST), by Yang and others, from the pictures of Acevedo and others, **CC BY 4.0**, on Zenodo.
- `text.npz`: 75 sentences as 512 numbers each, calculated with CLIP ViT-B/32 from OpenAI (MIT License).
- `out/vae_full.pt`, `out/vae_pixels.pt`: our trained encoders and decoders, 3.7 MB each, from `train_vae.py`.
- `out/dit.pt`: our trained Diffusion Transformer, 15 MB, from `train_dit.py`.
