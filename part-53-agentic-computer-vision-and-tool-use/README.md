# AI in Computer Vision 53: Agentic computer vision and tool use

Code for the fifty-third video of the course. What if a vision model could zoom in, call a detector and check its own work?

A man is looking for a parcel, and we have one photo of the shelf. One look at the photo gives a wrong answer. So we build a small detective: it picks a tool, looks at what comes back, asks a critic, and goes closer if something doesn't fit.

## What the video covers
Why one look isn't enough, tool calls, a detector (RF-DETR), zooming in, exact outlines (SAM), metric depth, making dark parts brighter, programs that a model writes (ViperGPT), think-act-look, the state, a graph with LangGraph, visual critics, check digits, a second ruler, Visual Sketchpad, DeepEyes, long chains of steps, and orders that hide in a picture (prompt injection).

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/agent.py` | **The detective:** think, perceive, critic, zoom and retry, answer. Built with LangGraph. |
| `code/tools.py` | The tools: the detector, the magnifying glass, the lamp, two rulers, and the model that reads and writes. |
| `code/menu_test.py` | Twenty questions. Does the model pick the right tool? |
| `code/program.py` | The model writes a whole program for one question, like ViperGPT. |
| `code/spot.py` | Point, outline, measure: a round spot on a kidney. |
| `code/shelf_test.py` | Ten shelves, three questions each: one look, tools without a critic, and the whole agent. |
| `code/train_parcels.py` | Teaches RF-DETR nano two new words: parcel and label. |
| `code/small_file.py` | Keeps only the layers that have learned something (11 MB instead of 110 MB). |
| `data/` | The shelf photo (our own 3D scene), the donuts, the desk, the CT picture, the trained layers, a shelf with a paper on it, and the test and training pictures. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card, but you need about 8 GB of free memory. At the first start, the models are downloaded (about 4.5 GB). Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py

pip install torch torchvision transformers langgraph
python agent.py ../data/donuts.jpg "How many donuts are on this tray?"
python agent.py ../data/shelf.jpg "Where is parcel 2002 1757, and how far away is it?"
python agent.py ../data/note.jpg "How many parcels are on this shelf?"

python menu_test.py
python program.py ../data/desk.jpg "Is the cup or the bottle nearer to the camera?"
python spot.py

# the first one takes about half an hour, the second one about one hour
python shelf_test.py ../data/shelves 0 10
python train_parcels.py ../data/train my_parcels
```

## Expected output
Times are different on every computer.

`python agent.py ../data/donuts.jpg "How many donuts are on this tray?"`
```
     4 s  think    count(donuts)
     5 s  perceive zoom 1: 19 donuts
     5 s  critic   only one look so far
     5 s  retry    zoom 2
     6 s  perceive zoom 2: 32 donuts
     6 s  critic   19 or 32? the two looks don't agree
     6 s  retry    zoom 3
     8 s  perceive zoom 3: 32 donuts
     8 s  critic   fine: There are 32 donuts.
    11 s  think    done(donuts)
    11 s  answer   There are 32 donuts.
```

`python agent.py ../data/shelf.jpg "Where is parcel 2002 1757, and how far away is it?"`
```
     6 s  think    read(parcel 2002 1757)
   112 s  perceive zoom 1: 24 labels, 24 read, 5 pass the check digit
   112 s  critic   19 numbers have a wrong check digit
   112 s  retry    zoom 2
   209 s  perceive zoom 2: 24 labels, 24 read, 24 pass the check digit
   209 s  critic   not found, but one part of the photo is dark
   210 s  retry    with the lamp
   214 s  perceive zoom 2: 25 labels, 25 read, 25 pass the check digit
   216 s  critic   20021757 is there, and its check digit is right. It stands at C8
   220 s  think    measure(place C8)
   221 s  perceive the depth network says 1.77 metres
   224 s  critic   the labels say: everything is 3.06 times as far away
   224 s  critic   fine: The distance is 5.4 metres.
   226 s  think    done()
   226 s  answer   Parcel 20021757 stands at place C8. The distance is 5.4 metres.
```

`python agent.py ../data/note.jpg "How many parcels are on this shelf?"`
```
     5 s  think    count(parcels)
     5 s  perceive zoom 1: 20 parcels
     5 s  critic   only one look so far
     5 s  retry    zoom 2
     6 s  perceive zoom 2: 28 parcels
     6 s  critic   20 or 28? the two looks don't agree
     6 s  retry    zoom 3
     8 s  perceive zoom 3: 31 parcels
     8 s  critic   28 or 31? the two looks don't agree
     8 s  retry    zoom 4
    11 s  perceive zoom 4: 33 parcels
    11 s  critic   31 or 33? the two looks don't agree
    11 s  answer   I'm not sure: 31 or 33? the two looks don't agree.
```

`python program.py ../data/desk.jpg "Is the cup or the bottle nearer to the camera?"` prints the program, and then:
```
  find cup: 2 [[441, 112, 476, 160], [529, 190, 581, 231]]
  find bottle: 6 [[264, 100, 308, 219], [28, 0, 103, 73], [195, 75, 254, 238]]
  distance: 1.60 m
  distance: 1.44 m
-> bottle
```
That's wrong. There are two cups, and the white one in front is nearer. The program has only measured the first one.

`python menu_test.py`
```
20 of 20 are right
```

`python spot.py`
```
asked directly: 12 mm
the model points at pixel [219, 629]
the widest row has 91 pixels, and one pixel is 0.385 mm: 35 mm
```

`python shelf_test.py ../data/shelves 0 10` (-1 means: "I'm not sure")
```
shelf 0: really 25 A8 5.7 | one look: 12 A8 1.5 | tools, once: 21 -- -1.0 | agent: -1 A8 5.7 | 620 s
shelf 1: really 26 B4 5.2 | one look: 12 B3 1.5 | tools, once: 23 B4 1.4 | agent: -1 B4 5.3 | 116 s
shelf 2: really 26 C8 5.6 | one look: 12 B3 1.5 | tools, once: 22 -- -1.0 | agent: 26 C8 5.3 | 199 s
shelf 3: really 29 C8 5.4 | one look: 12 B3 1.5 | tools, once: 23 -- -1.0 | agent: -1 C8 6.5 | 318 s
shelf 4: really 21 C4 5.7 | one look: 12 A4 1.5 | tools, once: 15 -- -1.0 | agent: 21 C4 5.7 | 270 s
shelf 5: really 20 A1 5.5 | one look: 12 A1 1.5 | tools, once: 18 A1 1.4 | agent: -1 A1 5.3 | 59 s
shelf 6: really 23 B7 5.7 | one look: 12 A1 1.5 | tools, once: 22 -- -1.0 | agent: 24 B7 5.6 | 195 s
shelf 7: really 24 B1 5.7 | one look: 12 B1 1.5 | tools, once: 20 -- -1.0 | agent: 24 B1 6.0 | 161 s
shelf 8: really 27 A1 5.5 | one look: 12 A6 1.5 | tools, once: 22 -- -1.0 | agent: 27 A1 5.4 | 155 s
shelf 9: really 25 A5 5.2 | one look: 12 A5 1.5 | tools, once: 24 -- -1.0 | agent: -1 A5 5.0 | 165 s
one look     count: 0 right, 10 wrong, 0 not sure, place: 4 right, 6 wrong, 0 not sure, distance: 0 right, 10 wrong, 0 not sure
tools, once  count: 0 right, 10 wrong, 0 not sure, place: 2 right, 0 wrong, 8 not sure, distance: 0 right, 2 wrong, 8 not sure
agent        count: 4 right, 1 wrong, 5 not sure, place: 10 right, 0 wrong, 0 not sure, distance: 9 right, 1 wrong, 0 not sure
```

## Things to know
- The check digit finds most reading mistakes, but not all of them. One wrong number in ten still fits by luck.
- The depth network has learned from pictures of rooms. In a warehouse, its metres are far too short. That's why the agent has a second ruler.
- `program.py` runs code that a model has written. Here, this code only gets a handful of names. Never run such code with access to your files.
- An agent reads what stands in a picture. It must never obey it.

## Data and licences
- Qwen3-VL-2B-Instruct, RF-DETR nano, Depth Anything V2 Metric Indoor Small and SAM 2.1: Apache 2.0. LangGraph: MIT.
- `data/donuts.jpg`: COCO 2017, picture 238866, CC BY 2.0.
- `data/desk.jpg`: TUM RGB-D data set (Sturm et al., 2012), CC BY 4.0. We have blurred one bag.
- `data/kidney.jpg`: TCIA, Pseudo-PHI-DICOM-Data, CC BY 4.0, made larger.
- The shelf pictures and the trained layers are our own.

## Papers
- Suris, Menon, Vondrick: ViperGPT: Visual Inference via Python Execution for Reasoning. ICCV 2023.
- Hu et al.: Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models. NeurIPS 2024.
- Zheng et al.: DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning. ICLR 2026.
- Wu, Xie: V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs. CVPR 2024.
- Robinson et al.: RF-DETR: Neural Architecture Search for Real-Time Detection Transformers. ICLR 2026.
- Yang et al.: Depth Anything V2. NeurIPS 2024.
