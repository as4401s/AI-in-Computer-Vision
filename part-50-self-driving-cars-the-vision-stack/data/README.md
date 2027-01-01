# The data of part 50

| File | What it is | Where it is from | Licence |
|---|---|---|---|
| `street.jpg` | One picture of a real street. We blurred plates and faces. | PandaSet, Hesai and Scale AI | CC BY 4.0 |
| `tracks.npz` | 13,788 pieces of movement: one second of the past and three seconds of the future, from 103 streets. We calculated them from the labelled boxes. | PandaSet, Hesai and Scale AI | CC BY 4.0 |
| `highway.npz` | 188 small pictures (200 x 66 pixels) of a real highway, and the way the driver really took. | comma2k19, comma.ai | MIT |
| `end_to_end.pt` | Our trained network for `end_to_end.py`. It has never seen the pictures in `highway.npz`. | trained by us | like this repository |
| `lane_perfect.pt`, `lane_recover.pt` | The two small drivers for `drift.py`. | trained by us in our own simulation | like this repository |

PandaSet: "PandaSet: Advanced Sensor Suite Dataset for Autonomous Driving", Xiao and others, 2021.
comma2k19: "A Commute in 2018", Schafer and others, 2018.
