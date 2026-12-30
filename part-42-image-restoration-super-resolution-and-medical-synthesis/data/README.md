# Data

- `cat.png`, `coffee.png`, `rocket.png`: from the examples of scikit-image. Chelsea the cat by Stéfan van der Walt, a cup of coffee by Rachel Michetti, and a rocket of SpaceX, all **CC0** (public domain).
- `painting.png`: a part of "Wheat Field with Cypresses" by Vincent van Gogh, 1889, The Metropolitan Museum of Art, **CC0**.
- `mri.npz`: brain scans of 26 people, 40 slices each with 224 x 224 pixels, from the open data set **OpenNeuro ds000102** (Kelly and others, "Flanker task"), licence **PDDL** (public domain). Persons 22 to 25 are only for the test. We made the k-space ourselves from the pictures. A real scanner also has several coils and noise of its own.
- `ct.npz` (four people) and `ct_test.npz` (one other person): slices of the belly with a quarter of the dose and with the full dose, from **Low Dose CT Image and Projection Data (LDCT-and-Projection-data)**, McCollough and others, The Cancer Imaging Archive, 2020, https://doi.org/10.7937/9npb-2637, licence **CC BY 4.0**. The authors of the data made the low dose in the computer: they added the right noise to the real measurement. We cut out the middle, made the slices smaller, and saved the values from -160 to 240 HU as 0 to 255. Please do not try to find out who these people are.
- `DejaVuSans-Bold.ttf`: for the numbers on our road signs, free licence of the DejaVu fonts.
- `out/*.pt`: our trained networks. DnCNN was trained with frames of films from Pexels, which we may not pass on. `make_photos.py` makes `photos.npy` from your own photos.
