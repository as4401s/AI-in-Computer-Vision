"""
tiny_cnn_shapes.py - the shape after every block, and the parameter count, for two real architectures.

What it does
    1. Walks a picture through a small convolutional network (3 x 32 x 32 in, 10 scores out),
       printing the shape after each block and counting its parameters.
    2. Does the same for the Vision Transformer ViT-B/16 (3 x 224 x 224 in, 1,000 scores out).
    3. If PyTorch and torchvision are installed, builds both models for real and checks that
       the counts printed above match the library. If they are missing the check is skipped.

What it needs
    Python 3.9 or newer. The tables use plain Python only.
    The optional check needs:  pip install torch torchvision

What to expect
    Two tables and the totals 25,578 and 86,567,656. The expected output is listed in the part README.

Counting rules used below (a "parameter" is one learned number)
    convolution   : kernel_height x kernel_width x input_channels x output_channels  + one bias per output channel
    linear layer  : inputs x outputs  + one bias per output
    normalisation : two numbers (a scale and a shift) per feature
    pooling, flatten: no parameters
"""

# ---------------------------------------------------------------------------
# Parameter formulas
# ---------------------------------------------------------------------------


def conv_params(in_channels, out_channels, kernel=3):
    """Parameters of a 2D convolution layer: one kernel per (input, output) pair plus biases."""
    return kernel * kernel * in_channels * out_channels + out_channels


def linear_params(inputs, outputs):
    """Parameters of a fully connected layer: a weight for every input-output pair plus biases."""
    return inputs * outputs + outputs


def norm_params(features):
    """Parameters of a layer normalisation: one scale and one shift per feature."""
    return 2 * features


def fmt(number):
    """Format an integer with thousands separators, for example 85,054,464."""
    return f"{number:,}"


# ---------------------------------------------------------------------------
# Table printing helpers (fixed column widths so the table lines up in any terminal)
# ---------------------------------------------------------------------------
NAME_WIDTH, SHAPE_WIDTH, PARAM_WIDTH = 24, 16, 12


def table_header():
    """Return the column titles line."""
    return "layer".ljust(NAME_WIDTH) + "output shape".ljust(SHAPE_WIDTH) + "parameters".rjust(PARAM_WIDTH)


def table_row(name, shape, params):
    """Return one table line: layer name, output shape and parameter count."""
    return name.ljust(NAME_WIDTH) + shape.ljust(SHAPE_WIDTH) + fmt(params).rjust(PARAM_WIDTH)


# ---------------------------------------------------------------------------
# 1. The small convolutional network
# ---------------------------------------------------------------------------


def small_cnn_rows():
    """Return (rows, total) for the small CNN: two convolution blocks and a final layer.

    Input is a 3 x 32 x 32 picture (3 channels, 32 rows, 32 columns).
    conv uses 3 x 3 kernels with padding 1, so height and width stay the same.
    pooling halves height and width (2 x 2 windows).
    """
    rows = []
    channels, size = 3, 32

    # Block 1: 16 filters over the 3 input channels, then 2 x 2 max pooling.
    p = conv_params(channels, 16)
    rows.append(("conv1 (16 filters)", f"16 x {size} x {size}", p))
    channels = 16
    size //= 2
    rows.append(("pool1", f"{channels} x {size} x {size}", 0))

    # Block 2: 32 filters over the 16 channels, then pooling again.
    p = conv_params(channels, 32)
    rows.append(("conv2 (32 filters)", f"32 x {size} x {size}", p))
    channels = 32
    size //= 2
    rows.append(("pool2", f"{channels} x {size} x {size}", 0))

    # Flatten: lay the 32 x 8 x 8 grid out as one long list of numbers.
    flat = channels * size * size
    rows.append(("flatten", f"{flat}", 0))

    # Final layer: one score for each of the 10 classes.
    rows.append(("final layer", "10", linear_params(flat, 10)))

    total = sum(r[2] for r in rows)
    return rows, total


# ---------------------------------------------------------------------------
# 2. Vision Transformer ViT-B/16
# ---------------------------------------------------------------------------


def vit_block_params(width=768, mlp_width=3072):
    """Parameters inside one Transformer block, returned as a dictionary of parts.

    A block = layer norm -> attention -> layer norm -> small two-layer network (MLP).
    Attention holds a query-key-value layer (width -> 3 x width) and an output layer (width -> width).
    """
    parts = {
        "two layer norms": 2 * norm_params(width),
        "attention: query, key, value": linear_params(width, 3 * width),
        "attention: output": linear_params(width, width),
        "MLP: expand": linear_params(width, mlp_width),
        "MLP: shrink": linear_params(mlp_width, width),
    }
    return parts


def vit_rows(image=224, patch=16, width=768, blocks=12, classes=1000):
    """Return (rows, total) for ViT-B/16 with a 3 x 224 x 224 input."""
    rows = []
    tokens = (image // patch) ** 2  # 14 x 14 = 196 patches

    # Patch layer: a convolution with a 16 x 16 kernel and step 16 cuts the picture into patches
    # and turns each one into a list of 768 numbers.
    rows.append(("patch layer", f"{tokens} x {width}", conv_params(3, width, kernel=patch)))

    # One extra "class token" is added to the front, and a position vector is added to every token
    # so the model knows where each patch came from.
    class_token = width
    positions = (tokens + 1) * width
    rows.append(("class token + position", f"{tokens + 1} x {width}", class_token + positions))

    # Twelve identical blocks (each with its own learned numbers).
    block_total = sum(vit_block_params(width).values())
    rows.append((f"{blocks} blocks", f"{tokens + 1} x {width}", blocks * block_total))

    # A final normalisation, then one linear layer from the class token to 1,000 scores.
    rows.append(("final normalisation", f"{tokens + 1} x {width}", norm_params(width)))
    rows.append(("output layer", f"{classes}", linear_params(width, classes)))

    total = sum(r[2] for r in rows)
    return rows, total


# ---------------------------------------------------------------------------
# 3. Optional check against real PyTorch models
# ---------------------------------------------------------------------------


def check_with_pytorch(small_total, vit_total):
    """Build both models with PyTorch and compare their real parameter counts with ours."""
    try:
        import torch
        from torch import nn
        from torchvision.models import vit_b_16
    except ImportError:
        print("PyTorch check skipped (install with: pip install torch torchvision).")
        return

    # The small CNN, written layer by layer.
    small = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 8 * 8, 10),
    )
    # A zero picture shows the real shape after every layer.
    x = torch.zeros(1, 3, 32, 32)
    shapes = []
    for layer in small:
        x = layer(x)
        shapes.append("x".join(str(s) for s in x.shape[1:]))
    small_real = sum(p.numel() for p in small.parameters())
    print("PyTorch check, small CNN : shapes", ", ".join(shapes))
    print(f"PyTorch check, small CNN : {fmt(small_real)} parameters ->",
          "matches" if small_real == small_total else "DIFFERENT")

    # ViT-B/16 with random weights (no download needed for counting).
    vit = vit_b_16(weights=None)
    vit_real = sum(p.numel() for p in vit.parameters())
    print(f"PyTorch check, ViT-B/16  : {fmt(vit_real)} parameters ->",
          "matches" if vit_real == vit_total else "DIFFERENT")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Print both tables, then run the optional PyTorch check."""
    small_rows, small_total = small_cnn_rows()
    print("Small CNN, input 3 x 32 x 32")
    print(table_header())
    for row in small_rows:
        print(table_row(*row))
    print(f"total parameters: {fmt(small_total)}")
    print()

    vit_table, vit_total = vit_rows()
    print("Vision Transformer ViT-B/16, input 3 x 224 x 224")
    print(table_header())
    for row in vit_table:
        print(table_row(*row))
    print(f"total parameters: {fmt(vit_total)}")
    print()

    # Where the 7,087,872 parameters of one block come from (shown in the video).
    print("Inside one ViT block:")
    for name, value in vit_block_params().items():
        print(f"  {name:30s}{fmt(value):>12s}")
    print(f"  {'one block':30s}{fmt(sum(vit_block_params().values())):>12s}")
    print()

    check_with_pytorch(small_total, vit_total)


if __name__ == "__main__":
    main()
