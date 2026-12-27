"""Where does an object query look? The attention of a trained DETR, and of the same network before its training.

What it needs:   torch, torchvision, transformers, opencv-python
What to expect:  how many of the 950 places get one half of the attention, and two pictures in the folder data
"""
import cv2
import numpy as np
import torch
from detr_tools import DATA, load_detr, photo, prepare


def forget(model):
    """Give the transformer and the 100 queries new, random weights. The backbone keeps what it has learned."""
    torch.manual_seed(0)
    for part in (model.model.encoder, model.model.decoder):
        for p in part.parameters():
            torch.nn.init.xavier_uniform_(p) if p.dim() > 1 else torch.nn.init.zeros_(p)
        for layer in part.modules():
            if isinstance(layer, torch.nn.LayerNorm):
                torch.nn.init.ones_(layer.weight)
    torch.nn.init.normal_(model.model.query_position_embeddings.weight)
    torch.nn.init.xavier_uniform_(model.model.input_projection.weight)
    torch.nn.init.zeros_(model.model.input_projection.bias)
    return model


@torch.no_grad()
def look(model, image, query):
    """The cross-attention of one query in the last decoder layer, as a map: rows x columns. All numbers together are 1."""
    x = prepare(image)
    a = model(pixel_values=x, output_attentions=True).cross_attentions[-1][0].mean(0)[query]      # mean of the 8 heads
    rows, cols = -(-x.shape[2] // 32), -(-x.shape[3] // 32)
    return a.reshape(rows, cols).numpy()


def half(weights):
    """How many places do we need for one half of the attention, if we start with the strongest one?"""
    return int(np.searchsorted(np.cumsum(np.sort(weights.ravel())[::-1]), .5)) + 1


def picture(image, weights, name):
    """Save the photo with the attention as light: dark places are not important for this query."""
    light = cv2.resize(weights / weights.max(), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    cv2.imwrite(str(DATA / name), (image * (.25 + .75 * light[:, :, None])).astype(np.uint8))


if __name__ == "__main__":
    model, bus = load_detr(attn_implementation="eager"), photo("street.jpg")
    trained = look(model, bus, 61)                             # query 61 finds the large bus
    picture(bus, trained, "attention_bus.jpg")
    picture(photo("luggage.jpg"), look(model, photo("luggage.jpg"), 43), "attention_suitcase.jpg")    # query 43: orange suitcase
    new = look(forget(model), bus, 61)
    print(f"{trained.size} places in the street photo")
    print(f"before the training: {half(new)} places get one half of the attention")
    print(f"after the training:  {half(trained)} places get one half of the attention")
