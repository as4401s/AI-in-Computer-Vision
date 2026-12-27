"""Look inside Grounding DINO: its parts, the way of one photo and one text, and where the words send the 900 queries.

What it needs:   torch, transformers, opencv-python, and in the first run the internet (690 MB)
What to expect:  parameters and shapes, and data/results/queries_*.jpg: the places in the photo that fit the words best
                 python look_inside.py my_photo.jpg "a blue mug" "a spoon"
"""
import sys
import cv2
import numpy as np
import torch
from open_tools import DATA, GroundingDINO


def count(module):
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    file = sys.argv[1] if len(sys.argv) > 1 else str(DATA / "pears.jpg")
    phrases = sys.argv[2:] or ["an apple", "a green pear"]
    photo, g = cv2.imread(file), GroundingDINO()
    parts = g.model.model
    print(f"Grounding DINO tiny: {count(g.model):,} parameters")
    for name, module in (("image backbone (Swin-T)", parts.backbone), ("text backbone (BERT)", parts.text_backbone),
                         ("feature enhancer, 6 layers", parts.encoder), ("decoder, 6 layers", parts.decoder)):
        print(f"   {name:28s} {count(module):12,}")

    for phrase in phrases:
        x = g.processor(images=photo[:, :, ::-1].copy(), text=phrase + ".", return_tensors="pt")
        with torch.no_grad():
            out = g.model(**x)
        picture, words = out.encoder_last_hidden_state_vision[0], out.encoder_last_hidden_state_text[0]
        print(f'"{phrase}": photo {tuple(x["pixel_values"].shape[2:])} -> {tuple(picture.shape)}, text -> {tuple(words.shape)}')

        # Language-guided query selection: every place of the photo times every word piece, the best word counts, the best 900 places win
        score = (out.enc_outputs_class[0, :, 1:len(words) - 2]).max(1).values
        best = score.topk(900).indices
        rows, cols = [int(np.ceil(s / 8)) for s in x["pixel_values"].shape[2:]]                  # the finest map: 100 x 150 places
        fine = best[best < rows * cols].numpy()
        small = cv2.resize(photo, (cols * 8, rows * 8)) // 3
        for i in fine:
            cv2.circle(small, (int(i % cols) * 8 + 4, int(i // cols) * 8 + 4), 4, (60, 210, 255), -1)
        cv2.imwrite(str(DATA / f"results/queries_{phrase.replace(' ', '_')}.jpg"), small)
        print(f"   {len(score):,} places, {len(fine)} of the 900 queries come from the finest map; best certainty {score.max().sigmoid():.2f}")
