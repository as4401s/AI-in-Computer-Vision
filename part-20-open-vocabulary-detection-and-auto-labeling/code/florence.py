"""Florence-2: one network that answers with text. Places in the photo are special words, from <loc_0> to <loc_999>.

What it needs:   torch, transformers, pillow, and in the first run the internet (463 MB)
What to expect:  a description of the photo, and the box of a phrase, as words and as pixels
                 python florence.py my_photo.jpg "a blue mug"
"""
import sys
import torch
from PIL import Image
from open_tools import DATA

if __name__ == "__main__":
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    file, phrase = (sys.argv[1:] + [None, None])[:2]
    photo = Image.open(file or DATA / "pears.jpg").convert("RGB")
    name = "florence-community/Florence-2-base"
    processor, model = AutoProcessor.from_pretrained(name), Florence2ForConditionalGeneration.from_pretrained(name).eval()
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
    for task, text in (("<CAPTION>", ""), ("<DETAILED_CAPTION>", ""), ("<OPEN_VOCABULARY_DETECTION>", phrase or "a green pear")):
        x = processor(text=task + text, images=photo, return_tensors="pt")
        with torch.no_grad():
            words = model.generate(**x, max_new_tokens=256, num_beams=3, do_sample=False)
        words = processor.batch_decode(words, skip_special_tokens=False)[0]
        print(f"{task} {text}\n   words:  {words}\n   answer: {processor.post_process_generation(words, task=task, image_size=photo.size)[task]}")
