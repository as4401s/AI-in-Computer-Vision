# Data of part 44

| File | What it is | Where it comes from |
|---|---|---|
| `out/mini_siglip.pt`, `out/mini_siglip.json` | Our two small encoders, and the table of eight pictures and eight sentences after every 25 steps | Trained by us with `mini_siglip.py train 2400` |
| `out/mini_vlm.pt` | Our small vision-language model: vision encoder, connector, language model | Trained by us with `mini_vlm.py train 5000` and `mini_vlm.py more 4000` |

The training needs no data files: `shelf_world.py` draws the pictures while the network learns.

For the scripts with Qwen3-VL, use a photo of your own. The pictures in the video:

- The highway from above: Kelly, Pexels, https://www.pexels.com/video/a-multi-lanes-highway-2293417/ (Pexels License), frame 320, made smaller to 960 x 540 pixels
- The castle: MARROS, Pexels, https://www.pexels.com/video/drone-footage-of-a-medieval-castle-11187237/ (Pexels License)
- The cup of coffee and the cat: sample pictures of scikit-image (`skimage.data.coffee()`, `skimage.data.chelsea()`), CC0
- The forklift: LOCO dataset, Technical University of Munich (public domain, CC0), see part 19
- The CT slice: TotalSegmentator dataset, University Hospital Basel (CC BY 4.0). It is in the folder of part 33
- The five parcels: our own 3D scene
