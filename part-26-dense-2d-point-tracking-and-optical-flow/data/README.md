# Data

| File | What it shows | Where it comes from | Licence |
|---|---|---|---|
| `clips/v_6719462.mp4` | cars and buses on a wet street | George Morina, Pexels, https://www.pexels.com/video/wide-angle-shot-of-a-busy-road-6719462/, fetched by `clips.py`, not stored here | Pexels License |
| `clips/v_3602483.mp4` | a road, filmed from a car that drives | Sher Lyn, Pexels, https://www.pexels.com/video/view-of-the-road-inside-a-moving-vehicle-3602483/, fetched by `clips.py`, not stored here | Pexels License |
| `clips/heart.ogv` | a beating heart, filmed with MRI | S. Zhang, M. Uecker, D. Voit, K.-D. Merboldt and J. Frahm, 2010, https://commons.wikimedia.org/wiki/File:Real-time_MRI_of_a_human_heart_(short-axis_view).ogv, fetched by `clips.py`, not stored here | CC BY 2.0 |
| `clips/robot/` | ten films of a robot that stacks blocks, with 30 points and their true places | TAP-Vid RGB-Stacking, Google DeepMind, https://github.com/google-deepmind/tapnet, fetched by `clips.py`, not stored here | CC BY 4.0 |
| `results/robot_NN.npz` | the places of the points: Lucas-Kanade, RAFT and BootsTAPIR | made by `drift_test.py` | same as this repository |
| `results/drift.npy` | how far away from the truth, for every point and picture | made by `drift_test.py` | same as this repository |
| `results/street_points.npz`, `results/heart_points.npz` | the points on the car and on the heart | made by the scripts | same as this repository |
| `results/*.jpg`, `results/*.mp4` | pictures and films with the answers | made by the scripts, not stored here because they show frames of the films | Pexels License |
