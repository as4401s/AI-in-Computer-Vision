"""Writes a model card for the X-ray network, from the real numbers.

What it needs: numpy, and data/xray_answers.npz. Run code/xray_report.py first
Run          : python code/model_card.py
"""
from pathlib import Path

import numpy as np

from metrics import auc, calibration, confusion, roc, scores

DATA = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    d = np.load(DATA / "xray_answers.npz")
    share = np.exp(d["test"] - d["test"].max(axis=1, keepdims=True))
    share /= share.sum(axis=1, keepdims=True)
    truth, answer = d["yt"], share.argmax(axis=1)
    table = confusion(truth, answer)
    s = scores(table)
    error, _ = calibration(share.max(axis=1), answer == truth)
    card = f"""# Model card: small X-ray network

**What it is for:** learning how to test a model. A picture of 28 x 28 pixels goes in, the share of pneumonia comes out.
**What it is not for:** any decision about a real person.
**Training photos:** 4,708 chest X-rays of children, PneumoniaMNIST (CC BY 4.0). Three out of four show pneumonia.
**Test photos:** {len(truth)} X-rays from the official test set.

| Number | Test |
|---|---|
| Accuracy | {100 * s['accuracy']:.1f} % |
| Recall (ill children found) | {100 * s['recall']:.1f} % |
| Precision (alarms that are right) | {100 * s['precision']:.1f} % |
| Healthy children with a false alarm | {table[0, 1]} of {table[0].sum()} |
| AUC | {auc(*roc(truth, share[:, 1])):.2f} |
| Calibration error | {100 * error:.1f} points |

**Known weak points:** too many false alarms, and too sure of itself. On the validation photos, it looked much better than on the test.
**Not tested:** adults, other clinics, other machines. Age, sex and machine are not known for the photos, so no subgroup could be checked.
"""
    (DATA / "model_card.md").write_text(card)
    print(card)
