"""
Step 5a: baseline model for the emotion classifier (model selection).

TF-IDF + one-vs-rest Logistic Regression on GoEmotions (28 labels, multi-label).
This gives the "simplest thing that could work" reference number that the
fine-tuned DistilRoBERTa has to beat.

Writes eval/emotion_baseline_metrics.json
"""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
EVAL = ROOT / "eval"
EVAL.mkdir(exist_ok=True)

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


def main():
    labels = json.loads((DATA / "emotion_labels.json").read_text(encoding="utf-8"))["labels"]
    Xtr_txt, ytr = load("train")
    Xte_txt, yte = load("test")

    t0 = time.time()
    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True
    )
    Xtr = vec.fit_transform(Xtr_txt)
    Xte = vec.transform(Xte_txt)

    clf = OneVsRestClassifier(
        LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"),
        n_jobs=-1,
    )
    clf.fit(Xtr, ytr)
    train_seconds = round(time.time() - t0, 1)

    # probability threshold chosen on standard GoEmotions practice
    proba = np.array([est.predict_proba(Xte)[:, 1] for est in clf.estimators_]).T
    pred = (proba >= 0.30).astype(int)

    per_class = f1_score(yte, pred, average=None, zero_division=0)
    metrics = {
        "model": "TF-IDF (1-2 grams, 100k feats) + LogisticRegression OvR",
        "threshold": 0.30,
        "train_seconds": train_seconds,
        "micro_f1": round(float(f1_score(yte, pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(yte, pred, average="macro", zero_division=0)), 4),
        "micro_precision": round(float(precision_score(yte, pred, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(yte, pred, average="micro", zero_division=0)), 4),
        "per_class_f1": {
            labels[i]: round(float(per_class[i]), 4) for i in range(N_LABELS)
        },
    }
    (EVAL / "emotion_baseline_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class_f1"}, indent=2))


if __name__ == "__main__":
    main()
