# Sample data

| File | What it is | Licence |
|---|---|---|
| `desk_color.png`, `desk_depth.png` | A real desk and its depth map (640 x 480; 5000 means one metre), from the TUM RGB-D data set (Sturm et al., 2012) | CC BY 4.0 |
| `street_range_mm.png`, `street_reflectivity.png`, `street_sensor.json` | One full turn of a real LiDAR (Ouster OS-1-128: 128 beams, 1,024 directions), from the sample data of the Ouster SDK. The angles of the beams come from the papers of the sensor. | BSD-3-Clause |
| `street_groups.npz` | Six groups of points that we cut out of the same street: four cars, a pole and a litter bin | BSD-3-Clause |
| `cup_celsius.npy`, `cup_photo.jpg` | A real cup of tea as temperatures (320 x 240) and as a photo, from the examples of FlirImageExtractor | MIT |

`depth_from_two_views.py` reads the motorcycle pair that comes with scikit-image (Middlebury stereo data, Scharstein et al., 2014).
`ct_slice.py` reads `CT_small.dcm`, a test file that comes with the pydicom package (MIT).
