"""Deformable attention from scratch: a query looks only at a few points, and learns where they should be.

What it needs:   torch, transformers, opencv-python
What to expect:  a check that our few lines give the same numbers as the package, and where one query looks in the street
"""
import torch
import torch.nn.functional as F
from transformers import DeformableDetrForObjectDetection
from detr_tools import corners, photo, prepare


class DeformableAttention(torch.nn.Module):
    """Every query looks at `points` places on each of `maps` maps, with `heads` heads."""

    def __init__(self, d=256, heads=8, maps=4, points=4):
        super().__init__()
        self.shape = heads, maps, points
        self.steps = torch.nn.Linear(d, heads * maps * points * 2)      # how far to go, to the right and down
        self.weight = torch.nn.Linear(d, heads * maps * points)         # how important every point is
        self.value = torch.nn.Linear(d, d)
        self.mix = torch.nn.Linear(d, d)

    def look(self, query, start, sizes):
        """The places where every query looks [n, heads, maps, points, 2] (0 to 1), and their weights."""
        n, (heads, maps, points) = len(query), self.shape
        steps = self.steps(query).view(n, heads, maps, points, 2)
        weight = self.weight(query).view(n, heads, maps * points).softmax(-1)
        return start[:, None, None, None] + steps / sizes.flip(-1)[None, None, :, None], weight

    def forward(self, query, start, features):
        """query [n, d], start [n, 2] (0 to 1), features: a list of maps [d, h, w]."""
        n, (heads, maps, points) = len(query), self.shape
        sizes = torch.tensor([f.shape[-2:] for f in features])
        places, weight = self.look(query, start, sizes)
        out = []
        for i, f in enumerate(features):
            d, h, w = f.shape
            value = self.value(f.flatten(1).T).T.reshape(heads, d // heads, h, w)
            spots = places[:, :, i].transpose(0, 1)
            found = F.grid_sample(value, spots * 2 - 1, align_corners=False)
            out.append(found)                                           # [heads, d / heads, n, points]
        found = torch.cat(out, -1)
        out = (found * weight.transpose(0, 1)[:, None]).sum(-1)
        return self.mix(out.permute(2, 0, 1).reshape(n, -1))


def copy_weights(ours, theirs):
    """Take the learned numbers of the finished package."""
    for a, b in [(ours.steps, theirs.sampling_offsets), (ours.weight, theirs.attention_weights), (ours.value, theirs.value_proj), (ours.mix, theirs.output_proj)]:
        a.load_state_dict(b.state_dict())


if __name__ == "__main__":
    model = DeformableDetrForObjectDetection.from_pretrained("SenseTime/deformable-detr").eval()    # Apache 2.0, about 160 MB
    last, seen = model.model.decoder.layers[-1].encoder_attn, {}
    last.register_forward_hook(lambda m, a, k, o: seen.update(k, first=a[0] if a else k["hidden_states"], out=o[0] if isinstance(o, tuple) else o), with_kwargs=True)
    image = photo("street.jpg")
    with torch.no_grad():
        result = model(pixel_values=prepare(image))
    sizes = [tuple(map(int, s)) for s in seen["spatial_shapes"]]
    print("four maps:", sizes, "together", sum(h * w for h, w in sizes), "places")
    flat, features = seen["encoder_hidden_states"][0], []
    for h, w in sizes:
        features.append(flat[:h * w].T.reshape(-1, h, w))
        flat = flat[h * w:]
    query = seen["first"][0] + seen["position_embeddings"][0]
    start = seen["reference_points"][0, :, 0]
    ours = DeformableAttention().eval()
    copy_weights(ours, last)
    with torch.no_grad():
        print("same numbers as the package:", bool(torch.allclose(ours(query, start, features), seen["out"][0], atol=1e-4)))
        places, weight = ours.look(query, start, torch.tensor(sizes))
    score, name = result.logits[0].sigmoid().max(-1)
    q = int(score.argmax())
    box = (corners(result.pred_boxes[0, q]) * torch.tensor([image.shape[1], image.shape[0]] * 2)).round().int().tolist()
    print(f"query {q}: {model.config.id2label[int(name[q])]} {score[q]:.2f}, box {box}, looks at {weight[q].numel()} points")
    xy = places[q].reshape(-1, 2) * torch.tensor([image.shape[1], image.shape[0]])
    for i in weight[q].flatten().argsort(descending=True)[:5]:
        print(f"   ({xy[i, 0]:.0f}, {xy[i, 1]:.0f})   weight {weight[q].flatten()[i] / 8:.3f}")
