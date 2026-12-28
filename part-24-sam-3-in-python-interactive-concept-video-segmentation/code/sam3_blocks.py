"""How large are the blocks of SAM 3? We build the network without its weights, and count the numbers in every block.

What it needs:   torch, transformers (tested with 5.27.1); no download, no licence form, and almost no memory
What to expect:  a table with the blocks and their parameters, in some seconds

The trick: on the device "meta", a network has all its shapes, but no numbers. So nothing has to be stored.
"""
import torch
from transformers import Sam3VideoConfig, Sam3VideoModel


def size(block):
    """How many parameters does a block have?"""
    return sum(p.numel() for p in block.parameters())


if __name__ == "__main__":
    with torch.device("meta"):
        net = Sam3VideoModel(Sam3VideoConfig())
    finder, follower = net.detector_model, net.tracker_model
    rows = [("the eye: image encoder", finder.vision_encoder),
            ("the ear: text encoder", finder.text_encoder),
            ("example boxes: exemplar encoder", finder.geometry_encoder),
            ("finder: fusion encoder", finder.detr_encoder),
            ("finder: decoder with 200 questions", finder.detr_decoder),
            ("finder: masks", finder.mask_decoder),
            ("finder: does it fit to the words?", finder.dot_product_scoring),
            ("follower: memory attention", follower.memory_attention),
            ("follower: mask decoder", follower.mask_decoder),
            ("follower: memory encoder", follower.memory_encoder),
            ("follower: its own view of the picture", net.tracker_neck)]
    for name, block in rows:
        print(f"{name:40s} {size(block):12,}   {100 * size(block) / size(net):5.1f} %")
    print(f"{'all of SAM 3':40s} {size(net):12,}")
    print("questions of the finder:", net.config.detector_config.detr_decoder_config.num_queries)
    print("layers of the memory attention:", net.config.tracker_config.memory_attention_num_layers)
    print("pictures in the memory bank:", net.config.tracker_config.num_maskmem)
    print("a picture is", net.config.detector_config.vision_config.backbone_config.image_size, "pixels wide, in squares of",
          net.config.detector_config.vision_config.backbone_config.patch_size)
