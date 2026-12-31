"""Every small number that the video calculates by hand (LoRA, four bits, IoU, POPE).

What it needs:   numpy
How to run it:   python worked_examples.py
"""
import numpy as np


def title(s):
    print("\n" + s + "\n" + "-" * len(s))


title("A box in numbers from 0 to 99: the pixel, divided by the size of the picture, times 100")
for pixel in (303, 128):
    print(f"pixel {pixel} of 512: {pixel} / 512 x 100 = {pixel / 512 * 100:.1f}  ->  {round(pixel / 512 * 100)}")

title("Training all numbers of a model: 16 bytes for each one")
print("the number itself 4 bytes + its gradient 4 bytes + the memory of the optimizer 8 bytes =", 4 + 4 + 8, "bytes")
print("2 billion numbers x 16 bytes =", int(2e9 * 16 / 1e9), "GB")

title("Low rank: two thin tables make a big one")
B, A = np.array([[1], [2], [0], [1]]), np.array([[3, 0, 1, 2]])
print("B (stands) x A (lies):")
print(B @ A)
print("numbers in the thin tables:", B.size + A.size, "  numbers in the big one:", (B @ A).size, "  rank:", np.linalg.matrix_rank(B @ A))
B2, A2 = np.array([[0], [1], [2], [1]]), np.array([[1, 2, 0, -1]])
print("two pairs, added: rank", np.linalg.matrix_rank(B @ A + B2 @ A2))
print(B @ A + B2 @ A2)


def notes(rows, columns, rank):
    """How many numbers does LoRA train for one table?"""
    return rank * rows + rank * columns


title("LoRA for one real table of our model, 576 x 576, rank 8")
print("the big table:", 576 * 576, "  the note: 8 x 576 + 8 x 576 =", notes(576, 576, 8), "  that is", 576 * 576 // notes(576, 576, 8), "times less")
print("pause and try, 100 rows, 50 columns, rank 2:", notes(100, 50, 2), "instead of", 100 * 50)
print("question 1, 200 rows, 200 columns, rank 4:", notes(200, 200, 4))
tables = [(576, 576), (192, 576), (192, 576), (576, 576), (1536, 576), (1536, 576), (576, 1536)]          # q, k, v, o, gate, up, down
one = sum(notes(r, c, 8) for r, c in tables)
print("one layer with seven tables:", one, "  thirty layers:", 30 * one, "  the bridge 12,288 -> 576:", notes(576, 12288, 8))
total = 30 * one + notes(576, 12288, 8)
print(f"together: {total:,} numbers in {30 * 7 + 1} notes = {total / 256_484_928:.1%} of the model")

title("The formula y = W x + s B A x")
rng = np.random.default_rng(0)
W, x, a, b = rng.normal(size=(4, 4)), rng.normal(size=4), rng.normal(size=(2, 4)), np.zeros((4, 2))
print("at the beginning, B is zero, so the note says nothing:", np.allclose(W @ x + 2 * b @ a @ x, W @ x))

title("Four bits")
print("4 bits can be on or off in", 2 ** 4, "ways.  32 bits / 64 numbers =", 32 / 64, "bits more for every number, because of the scale")
print("pause and try, 4 billion numbers with 4 bits:", 4e9 * 4 / 8 / 1e9, "GB")
print("question 2, 8 billion numbers with 4 bits:", 8e9 * 4 / 8 / 1e9, "GB")

title("Intersection over union: two boxes, 20 wide and 20 high, and ours is 5 too far to the right")
overlap = (20 - 5) * 20
print("overlap 15 x 20 =", overlap, "  both together 400 + 400 - 300 =", 400 + 400 - overlap, "  IoU =", overlap / (800 - overlap))

title("POPE: half of the right answers are yes, half are no")
right = np.array([1, 0] * 50)
print("question 3, a model that always says yes is right in", f"{(right == 1).mean():.0%}")
