# Data of part 47

| File | What it is | Where it comes from |
|---|---|---|
| `robot/*.jpg` | 1,128 pictures of our robot arm with three cups and a bin: 960 for the training, 168 from tables of the test | Our own 3D scene |
| `robot.json` | For every picture: the place of the hand, the cups and the bin, and the next 16 movements for each cup | A small program that plays the person |
| `out/small_vla.pt` | Our trained action expert (5.2 million numbers), and the 128 directions for the eye | Trained by us |

Places are in units of 30 cm: right, up, to the front.
