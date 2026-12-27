"""One way through DETR, step by step, with the shape after every step and the parameters of every part.

What it needs:   torch, transformers, opencv-python
What to expect:  the shapes for our street, the parameters, and a check: our six lines give the same answer as the package
"""
import torch
from detr_tools import load_detr, photo, prepare


def count(part):
    """The number of learned values in a part of the network."""
    return sum(p.numel() for p in part.parameters())


def parts(model):
    """The parts of DETR as simple functions."""
    m = model.model
    grid = {}

    def backbone(x):
        mask = torch.ones(x.shape[0], *x.shape[-2:], dtype=torch.long)
        maps = m.backbone(x, mask)
        grid["hw"] = maps[-1][0].shape[-2:]
        return maps[-1][0]

    def positions():
        h, w = grid["hw"]
        return m.position_embedding((1, 256, h, w), "cpu", torch.float32, torch.ones(1, h, w, dtype=torch.long))

    def transformer(tokens, pos, queries):
        pos = pos if pos.dim() == 3 else pos.flatten(2).transpose(1, 2)
        memory = m.encoder(inputs_embeds=tokens, spatial_position_embeddings=pos).last_hidden_state
        empty = torch.zeros_like(queries)[None]
        return m.decoder(inputs_embeds=empty, spatial_position_embeddings=pos, object_queries_position_embeddings=queries[None],
                         encoder_hidden_states=memory).last_hidden_state

    return backbone, m.input_projection, positions, transformer, m.query_position_embeddings.weight, \
        model.class_labels_classifier, model.bbox_predictor


if __name__ == "__main__":
    model = load_detr()
    x = prepare(photo("street.jpg"))
    backbone, project, positions, transformer, queries, name_head, box_head = parts(model)
    with torch.no_grad():
        features = backbone(x)
        small = project(features)
        tokens = small.flatten(2).transpose(1, 2)
        out = transformer(tokens, positions(), queries)
        names = name_head(out)
        boxes = box_head(out).sigmoid()
        package = model(pixel_values=x)
    for text, t in [("photo", x), ("features", features), ("small", small), ("tokens", tokens), ("queries", queries), ("out", out), ("names", names), ("boxes", boxes)]:
        print(f"{text:9s} {str(list(t.shape)):>21s}")
    print("same answer as the package:", bool(torch.allclose(names, package.logits, atol=1e-4) and torch.allclose(boxes, package.pred_boxes, atol=1e-5)))
    m = model.model
    print("\nparameters")
    for text, part in [("backbone ResNet-50", m.backbone), ("1 x 1 convolution", m.input_projection), ("encoder, 6 layers", m.encoder), ("decoder, 6 layers", m.decoder),
                       ("100 object queries", m.query_position_embeddings), ("name head", model.class_labels_classifier), ("box head", model.bbox_predictor)]:
        print(f"{text:19s} {count(part):>11,}")
    print(f"{'together':19s} {count(model):>11,}")
