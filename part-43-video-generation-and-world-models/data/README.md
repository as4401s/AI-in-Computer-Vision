# Data of part 43

| File | What it is | Where it comes from |
|---|---|---|
| `ball_films/film_00.jpg` to `film_15.jpg` | 16 small films of a ball that rolls over a table. Every file is a strip of 17 pictures of 256 x 256 pixels: 16 moments, and the table without the ball | Made by us in 3D (three.js). The pictures of the wood and of the wall come from the three.js examples (MIT licence) |
| `out/table.pt` | Our small world model of the table: encoder, predictor, painter | Trained by us with `world_model.py table 6000` and `world_model.py paint table` |
| `out/road.pt` | Our small world model of the street, with the crash reader | Trained by us with `world_model.py road 4000` and `world_model.py paint road` |

The training needs no data files. The two small worlds (`table_world.py` and `road_world.py`) make their pictures while the network learns.

`wan_vae.py` needs a film of your own with at least 17 frames. In the video, we use a highway from above: Kelly, Pexels, https://www.pexels.com/video/a-multi-lanes-highway-2293417/ (Pexels License).

These networks are downloaded one time by the scripts:

| Script | Network | Size | Licence |
|---|---|---|---|
| `wan_vae.py` | VAE of Wan 2.1 (Alibaba) | 508 MB | Apache 2.0 |
| `fill_the_hole.py` | V-JEPA 2, ViT-L (Meta) | 1.3 GB | MIT |
| `generate_video.py` | Stable Diffusion 1.5 | 2.1 GB | CreativeML OpenRAIL-M |
| `generate_video.py` | AnimateDiff-Lightning, 4 steps (ByteDance) | 0.9 GB | CreativeML OpenRAIL-M |
