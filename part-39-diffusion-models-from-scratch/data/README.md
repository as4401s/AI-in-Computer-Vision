# Data

The data sets are not in this folder. `pictures.py` loads them into `sets/` when you need them for the first time.

- **Fashion-MNIST**, 70,000 pictures of clothes, 28 x 28 pixels, Xiao, Rasul and Vollgraf, **MIT License**.
- **MNIST**, 70,000 handwritten digits, 28 x 28 pixels, LeCun, Cortes and Burges, **CC BY-SA 3.0**.
- **BloodMNIST** (part of MedMNIST), 17,092 blood cells of eight kinds, 28 x 28 pixels, by Yang and others, from the pictures of Acevedo and others, **CC BY 4.0**, on Zenodo.

In this folder:

- `photo.jpg`: our own 3D picture for `watermark.py`. The scanned mug comes from the YCB-Video data set (MIT License), and the place around it is `venice_sunset` from Poly Haven (CC0).
- `out/points.pt`, `out/small.pt`, `out/blood.pt`: our trained networks, 0.4 MB, 2.7 MB and 2.7 MB. We trained them with `points.py` and `train_images.py`.
