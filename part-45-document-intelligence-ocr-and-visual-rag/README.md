# AI in Computer Vision 45: Document Intelligence, Scene-Text OCR 2.0 and Visual RAG: ColPali

Code for the forty-fifth video of the course. How does a computer read a crumpled shipping label, a table or a blueprint?

First we read the old way, with many small steps, and see where the chain breaks. Then one network reads the whole page (OCR 2.0). And then we find the right page among many, only by looking at the pages (ColPali).

## What the video covers
Classical OCR as a chain, how small mistakes multiply, the character error rate, a table that loses its dots, GOT-OCR 2.0 with all shapes, 256 tokens for a page, Markdown, HTML and LaTeX, JSON with a vision-language model, a blueprint, small readers of 2026, visual RAG, one list per page against many, late interaction and MaxSim by hand, ColPali, ViDoRe, what an index costs, invented text, a check digit, confidence, a dose report, and a parcel station.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand, with MaxSim. Needs only NumPy. |
| `code/crumpled_labels.py` | Draws box numbers on paper and crumples them. |
| `code/two_readers.py` | **The race:** a chain of small steps against one small network from end to end, on the same crumpled labels. |
| `code/read_label.py`, `code/label_reading.ipynb` | Read a photo of a label with GOT-OCR 2.0, check it, or get the facts as JSON from Qwen3-VL. As a script and as a notebook. |
| `code/watch_it_read.py` | Which of the 256 picture tokens does GOT look at, while it writes a word? |
| `code/page_search.py`, `code/questions.json` | **Visual search:** find the right page of a PDF with many vectors per page and MaxSim, and our 30 questions. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. Our small trained readers are in `data/out`, so you can start at once.

```
pip install -r ../../requirements.txt
python worked_examples.py
python two_readers.py test
python two_readers.py sure

# GOT-OCR 2.0: 1.5 GB at the first start, about 4 GB of memory
python read_label.py ../data/labels/much_00.jpg
python read_label.py ../data/labels/very_12.jpg
python read_label.py black
python read_label.py page.png --format
python watch_it_read.py page.png 150

# Qwen3-VL-2B: 4.3 GB at the first start, about 10 GB of memory
python read_label.py ../data/labels/much_00.jpg --json

# visual search in any PDF: 1 GB at the first start, about 10 to 20 seconds per page without a graphics card
python page_search.py index manual.pdf
python page_search.py ask "a man loads bags into a machine"
python page_search.py test          # our 30 questions, only for the manual named in data/README.md

# train the two small readers yourself, without a graphics card
python two_readers.py train         # about 25 minutes
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
A chain of four steps, and each one is right 9 times out of 10
--------------------------------------------------------------
after step 1, 2, 3 and 4: [0.9  0.81 0.73 0.66]
pause and try, three steps with 0.8: 0.51
question 1, two steps with 0.9: 0.81

A tracking number with twelve digits, and every digit is right 99 times out of 100
----------------------------------------------------------------------------------
all twelve are right: 0.89   so about every 9 th number is wrong

The character error rate
------------------------
the label says 48277, the computer reads 4327: 2 repairs / 5 digits = 0.4

The eye of GOT: pixels, patches, tokens
---------------------------------------
1024 / 16 = 64 patches in a row. Two layers pack 2 x 2: 32 and then 16
tokens for a page: 256   letters of our page for one token: 7.2
pause and try, 640 x 640 pixels: 100 tokens

MaxSim: every word takes its best piece, and then we add
--------------------------------------------------------
page 1         best pieces [0.9 0.8]   sum 1.7
page 2         best pieces [0.9 0.2]   sum 1.1
pause and try  best pieces [0.6 0.7]   sum 1.3
question 2: 2.0

What does the index cost? (ColPali)
-----------------------------------
1,030 vectors x 128 numbers x 2 bytes = 263680 bytes for a page, and 264 GB for a million pages

A digit that checks
-------------------
4827: sum 33, so the last digit is 7 - it fits
1609: sum 18, so the last digit is 2 - it fits
1009: sum 12, so the last digit is 8 - but it is 2: something is wrong
12: sum 5, so the last digit is 5 

The dose report: do the four numbers fit to the total?
------------------------------------------------------
4.2 + 152.6 + 268.1 + 407.4 = 832.3   and with a lost dot: 2205.7
```

### `two_readers.py test`
```
crumpled   cut right   digit right   PIPELINE   END TO END     (new labels, all digits must be right)
    0.00      75.6 %      100.0 %      75.6 %     100.0 %
    0.25      72.8 %      100.0 %      72.8 %     100.0 %
    0.50      67.0 %       98.7 %      62.6 %      96.6 %
    0.75      44.8 %       90.8 %      31.4 %      85.8 %
    1.00      28.6 %       75.1 %      12.4 %      69.6 %
```
On flat paper, the chain already loses a quarter of the labels, because some thick digits touch each other. Our cutting is simple on purpose. A real OCR program cuts better, but it has the same weak place.

### `two_readers.py sure`
```
2000 new labels, and 184 of them are read wrong
every digit at least 50 % sure:  1903 go through, 117 of them are wrong,   97 go to a person
every digit at least 80 % sure:  1677 go through,  22 of them are wrong,  323 go to a person
every digit at least 90 % sure:  1575 go through,   8 of them are wrong,  425 go to a person
every digit at least 98 % sure:  1355 go through,   1 of them are wrong,  645 go to a person
```

### `read_label.py`
```
$ python read_label.py ../data/labels/very_12.jpg
SER VI FROM STAN 9 B is ket Way 20519 Clawton TO Min 10092 WEIGHT 3.8 kg

How sure? The first token: 65 %   all tokens, on average: 75 %
box number 10092 - the check digit should be 8: read it again!

$ python read_label.py black
20935021/36129/20190530 11:12

How sure? The first token: 8 %   all tokens, on average: 84 %
```
The picture was completely black. The reader writes something anyway.

### `watch_it_read.py`, with page 23 of the manual
```
' defined'         row 16  column  5
' above'           row 16  column  6
'.\n'              row 16  column  6
99.3 % of all steps go forward, or stay
```

### `page_search.py test`
| 30 questions | Right page on place 1, words from the page (15) | only visible in the picture (15) |
|---|---|---|
| Text search (BM25) | 8 | 2 |
| One vector per page | 3 | 1 |
| MaxSim | 13 | 7 |

The text search is only for comparison and is not in the script. This is a small test with one manual. The big test is ViDoRe, in the ColPali paper.

## What to remember
- With a big drawing or a dense table, show the model one piece at a time. On the whole page, Qwen3-VL answered one of three table questions right. With the table cut out, it was three of three.
- A reader never says "I can't read this". Use what the page gives you: check digits, sums, a scale.
- Believe a text only when the model is sure enough, and send the rest to a person.

## Models and licences
- GOT-OCR 2.0 (`stepfun-ai/GOT-OCR-2.0-hf`): Apache License 2.0
- ColModernVBERT (`ModernVBERT/colmodernvbert-merged`): MIT License
- Qwen3-VL-2B-Instruct (Alibaba): Apache License 2.0
- Our two small readers and the labels: same licence as this repository

## Sources
- Wei and others, General OCR Theory: Towards OCR-2.0 via a Unified End-to-end Model, 2024: https://arxiv.org/abs/2409.01704
- Faysse and others, ColPali: Efficient Document Retrieval with Vision Language Models, ICLR 2025: https://arxiv.org/abs/2407.01449
- Khattab and Zaharia, ColBERT, 2020: https://arxiv.org/abs/2004.12832
- ModernVBERT, 2025: https://arxiv.org/abs/2510.01149
- Bai and others, Qwen2.5-VL Technical Report, 2025: https://arxiv.org/abs/2502.13923
- DeepSeek-OCR, 2025: https://arxiv.org/abs/2510.18234
- PaddleOCR-VL 1.5, 2026: https://arxiv.org/abs/2601.21957
- GLM-OCR, 2026: https://arxiv.org/abs/2603.10910
