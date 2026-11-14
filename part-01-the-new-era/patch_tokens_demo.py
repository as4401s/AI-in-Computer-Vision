"""Turn a tiny RGB image into spatial patch summaries, then reuse the summaries.

Run with the existing Tutorial graphics Python. NumPy handles the arrays and
Pillow saves inspection images. This is a deliberately simple, hand-written
representation: it does not load, train, or run DINOv3 or another neural network.
The outputs explain an interface, rather than reproduce a research benchmark.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from PIL import Image
import PIL


IMAGE_SIDE = 32
PATCH_SIDE = 16
CHANNELS = 3
OUTPUT_DIRECTORY = Path(__file__).resolve().parents[1] / "data"


def make_example_image() -> np.ndarray:
    """Make four solid-color regions so every computed value is easy to check."""
    image = np.zeros((IMAGE_SIDE, IMAGE_SIDE, CHANNELS), dtype=np.uint8)
    image[:PATCH_SIDE, :PATCH_SIDE] = [255, 0, 0]
    image[:PATCH_SIDE, PATCH_SIDE:] = [0, 255, 0]
    image[PATCH_SIDE:, :PATCH_SIDE] = [0, 0, 255]
    image[PATCH_SIDE:, PATCH_SIDE:] = [255, 255, 255]
    return image


def patchify(image: np.ndarray, patch_side: int) -> np.ndarray:
    """Keep each square patch's pixels and list patches in row-major order."""
    if image.ndim != 3 or image.shape[2] != CHANNELS:
        raise ValueError("The image must have shape [height, width, 3].")
    height, width, _ = image.shape
    if patch_side <= 0 or height % patch_side or width % patch_side:
        raise ValueError("A positive patch size must divide height and width.")
    # Split each spatial axis into a patch-grid axis and a within-patch axis.
    grid = image.reshape(height // patch_side, patch_side,
                         width // patch_side, patch_side, CHANNELS)
    # Move the two grid axes next to each other, preserving RGB within a pixel.
    return grid.transpose(0, 2, 1, 3, 4).reshape(-1, patch_side, patch_side, CHANNELS)


def mean_rgb_tokens(patches: np.ndarray) -> np.ndarray:
    """Describe a patch by three mean channel values in the range zero to 255."""
    # Averaging is our chosen toy encoder; real ViTs learn richer representations.
    return patches.astype(np.float32).mean(axis=(1, 2))


def red_patch_flags(tokens: np.ndarray) -> np.ndarray:
    """Reuse the three-value summaries to ask a small, precisely defined question."""
    # The thresholds define 'red' for this illustration, not a learned category.
    return (tokens[:, 0] > 191.25) & (tokens[:, 1] < 63.75) & (tokens[:, 2] < 63.75)


def red_region_outputs(flags: np.ndarray) -> tuple[np.ndarray, list[int] | None]:
    """Expand patch decisions into a pixel mask and a bounding rectangle."""
    grid_side = IMAGE_SIDE // PATCH_SIDE
    patch_grid = flags.reshape(grid_side, grid_side)
    mask = np.repeat(np.repeat(patch_grid, PATCH_SIDE, axis=0), PATCH_SIDE, axis=1)
    rows, columns = np.where(mask)
    if not len(rows):
        return mask, None
    # Right and bottom are exclusive: [0, 0, 16, 16] covers sixteen by sixteen.
    box = [int(columns.min()), int(rows.min()),
           int(columns.max() + 1), int(rows.max() + 1)]
    return mask, box


def make_mean_collision() -> tuple[np.ndarray, np.ndarray]:
    """Create different patterns that become identical after mean-color pooling."""
    vertical = np.zeros((PATCH_SIDE, PATCH_SIDE, CHANNELS), dtype=np.uint8)
    horizontal = np.zeros_like(vertical)
    vertical[:, PATCH_SIDE // 2:] = 255
    horizontal[PATCH_SIDE // 2:, :] = 255
    return vertical, horizontal


def save_nearest_preview(image: np.ndarray, filename: str) -> None:
    """Enlarge without smoothing so the saved picture preserves every input pixel."""
    Image.fromarray(image).resize((512, 512), Image.Resampling.NEAREST).save(
        OUTPUT_DIRECTORY / filename)


def main() -> None:
    """Write exact numerical results and original synthetic inspection images."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    image = make_example_image()
    patches = patchify(image, PATCH_SIDE)
    tokens = mean_rgb_tokens(patches)
    # A batch axis groups images; this experiment processes exactly one image.
    batched_tokens = tokens[np.newaxis, ...]
    flags = red_patch_flags(tokens)
    mask, box = red_region_outputs(flags)
    vertical, horizontal = make_mean_collision()
    collision_tokens = mean_rgb_tokens(np.stack([vertical, horizontal]))
    swapped = image.copy()
    swapped[:PATCH_SIDE, :PATCH_SIDE] = image[PATCH_SIDE:, :PATCH_SIDE]
    swapped[PATCH_SIDE:, :PATCH_SIDE] = image[:PATCH_SIDE, :PATCH_SIDE]
    swapped_tokens = mean_rgb_tokens(patchify(swapped, PATCH_SIDE))
    global_mean = image.astype(np.float32).mean(axis=(0, 1))
    swapped_global_mean = swapped.astype(np.float32).mean(axis=(0, 1))

    # These checks test the expected learner-visible outcome and a real failure.
    assert patches.shape == (4, 16, 16, 3)
    assert batched_tokens.shape == (1, 4, 3)
    np.testing.assert_array_equal(tokens, [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]])
    assert flags.tolist() == [True, False, False, False]
    assert int(mask.sum()) == 256 and box == [0, 0, 16, 16]
    assert not np.array_equal(vertical, horizontal)
    np.testing.assert_array_equal(collision_tokens[0], collision_tokens[1])
    np.testing.assert_array_equal(global_mean, swapped_global_mean)
    assert not np.array_equal(image, swapped)

    Image.fromarray(image).save(OUTPUT_DIRECTORY / "synthetic_rgb_32x32.png")
    save_nearest_preview(image, "synthetic_rgb_preview.png")
    save_nearest_preview(mask.astype(np.uint8) * 255, "red_mask_preview.png")
    save_nearest_preview(vertical, "failure_vertical.png")
    save_nearest_preview(horizontal, "failure_horizontal.png")
    save_nearest_preview(swapped, "swapped_layout_preview.png")
    np.save(OUTPUT_DIRECTORY / "mean_rgb_tokens.npy", tokens)

    results = {
        "scope": "Executed hand-written toy encoder and heads; no pretrained model inference.",
        "input_shape_hwc": list(image.shape),
        "input_shape_bchw_if_batched": [1, CHANNELS, IMAGE_SIDE, IMAGE_SIDE],
        "patch_side_pixels": PATCH_SIDE,
        "patch_count": int(patches.shape[0]),
        "patch_pixels_shape_nppc": list(patches.shape),
        "toy_tokens_shape_bnd": list(batched_tokens.shape),
        "toy_tokens_row_major": tokens.tolist(),
        "swapped_toy_tokens_row_major": swapped_tokens.tolist(),
        "normalized_toy_tokens_row_major": (tokens / 255.0).tolist(),
        "red_patch_flags": flags.tolist(),
        "red_mask_pixels": int(mask.sum()),
        "red_box_xyxy_exclusive": box,
        "global_mean_collision": {
            "original_and_swapped_images_are_different": True,
            "swap": "red and blue: the top-left and bottom-left quadrants",
            "both_mean_rgb": global_mean.tolist(),
            "meaning": "One global color average loses where colors occur; spatial token order retains it.",
        },
        "failure": {
            "vertical_and_horizontal_images_are_different": True,
            "both_mean_rgb": collision_tokens[0].tolist(),
            "descriptor_distance": float(np.linalg.norm(collision_tokens[0] - collision_tokens[1])),
            "meaning": "Mean RGB discards within-patch arrangement; equal features do not prove equal images.",
        },
        "dinov3_model_card_shape_arithmetic_only": {
            "image_side": 224, "patch_side": 16, "grid_side": 14,
            "patch_tokens": 196, "class_tokens": 1, "register_tokens": 4,
            "total_tokens": 201,
            "not_run": True,
        },
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "pillow": PIL.__version__, "machine": platform.machine()},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (OUTPUT_DIRECTORY / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
