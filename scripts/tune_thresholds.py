"""
Step 7b: per-class decision-threshold tuning for the emotion classifier.

A single global threshold (0.30) lets frequent classes dominate: rare emotions
like grief never cross it and score F1 = 0. Fix: for each of the 28 classes,
pick the threshold that maximizes F1 on the VALIDATION split, then evaluate
once on the TEST split with those frozen thresholds.

Updates eval/emotion_metrics.json (adds "tuned" section) and writes the
thresholds next to the model so the app uses them at inference.
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
EVAL = ROOT / "eval"
MODEL = ROOT / "models" / "emotion-distilroberta"
N_LABELS = 28


def load(split):
    texts, ys = [], []
    with open(DATA / f"emotion_{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            y = np.zeros(N_LABELS, dtype=np.int8)
            y[row["labels"]] = 1
            texts.append(row["text"])
            ys.append(y)
    return texts, np.array(ys)


@torch.no_grad()
def predict(texts, tok, model, device, bs=128):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=128,
                  padding=True, return_tensors="pt").to(device)
        out.append(torch.sigmoid(model(**enc).logits).cpu().numpy())
    return np.vstack(out)


def main():
    labels = json.loads((DATA / "emotion_labels.json").read_text(encoding="utf-8"))["labels"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL)).to(device).eval()

    Xv, yv = load("val")
    Xt, yt = load("test")
    pv = predict(Xv, tok, model, device)
    pt = predict(Xt, tok, model, device)

    # tune per-class threshold on validation
    grid = np.arange(0.05, 0.75, 0.05)
    thresholds = np.full(N_LABELS, 0.30)
    for c in range(N_LABELS):
        best_f1, best_t = -1.0, 0.30
        for t in grid:
            f1 = f1_score(yv[:, c], (pv[:, c] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[c] = best_t

    pred = (pt >= thresholds[None, :]).astype(int)
    per_class = f1_score(yt, pred, average=None, zero_division=0)
    tuned = {
        "micro_f1": round(float(f1_score(yt, pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(yt, pred, average="macro", zero_division=0)), 4),
        "micro_precision": round(float(precision_score(yt, pred, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(yt, pred, average="micro", zero_division=0)), 4),
        "per_class_f1": {labels[i]: round(float(per_class[i]), 4) for i in range(N_LABELS)},
        "thresholds": {labels[i]: round(float(thresholds[i]), 2) for i in range(N_LABELS)},
        "method": "per-class threshold maximizing F1 on validation split",
    }

    metrics = json.loads((EVAL / "emotion_metrics.json").read_text(encoding="utf-8"))
    metrics["tuned"] = tuned
    (EVAL / "emotion_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (MODEL / "thresholds.json").write_text(
        json.dumps({"labels": labels, "thresholds": thresholds.tolist()}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({k: tuned[k] for k in ("micro_f1", "macro_f1")}, indent=2))


if __name__ == "__main__":
    main()
