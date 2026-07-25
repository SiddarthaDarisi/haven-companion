"""
Step 5b-6: fine-tune DistilRoBERTa on GoEmotions (28-label multi-label).

This is the per-message emotion/state classifier that runs alongside the LLM
in the app and powers the mood-tracking dashboard.

Writes models/emotion-distilroberta/  and  eval/emotion_metrics.json
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
EVAL = ROOT / "eval"
OUT = ROOT / "models" / "emotion-distilroberta"
EVAL.mkdir(exist_ok=True)

N_LABELS = 28
BASE = "distilroberta-base"
THRESH = 0.30


def load(split):
    rows = []
    with open(DATA / f"emotion_{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            y = np.zeros(N_LABELS, dtype=np.float32)
            y[row["labels"]] = 1.0
            rows.append({"text": row["text"], "labels": y.tolist()})
    return Dataset.from_list(rows)


def metrics_from(pred_logits, y_true):
    proba = 1 / (1 + np.exp(-pred_logits))
    pred = (proba >= THRESH).astype(int)
    return {
        "micro_f1": round(float(f1_score(y_true, pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        "micro_precision": round(float(precision_score(y_true, pred, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(y_true, pred, average="micro", zero_division=0)), 4),
    }


def main():
    labels = json.loads((DATA / "emotion_labels.json").read_text(encoding="utf-8"))["labels"]
    tok = AutoTokenizer.from_pretrained(BASE)

    def tok_fn(batch):
        return tok(batch["text"], truncation=True, max_length=128)

    dtrain = load("train").map(tok_fn, batched=True, remove_columns=["text"])
    dval = load("val").map(tok_fn, batched=True, remove_columns=["text"])
    dtest = load("test").map(tok_fn, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE,
        num_labels=N_LABELS,
        problem_type="multi_label_classification",
        id2label={i: l for i, l in enumerate(labels)},
        label2id={l: i for i, l in enumerate(labels)},
    )

    args = TrainingArguments(
        output_dir=str(ROOT / "models" / "emotion-ckpt"),
        num_train_epochs=3,
        per_device_train_batch_size=64,
        per_device_eval_batch_size=128,
        learning_rate=3e-5,
        weight_decay=0.01,
        warmup_ratio=0.06,
        bf16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=50,
        report_to=[],
        dataloader_num_workers=0,
    )

    from transformers import DataCollatorWithPadding

    t0 = time.time()
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dtrain,
        eval_dataset=dval,
        data_collator=DataCollatorWithPadding(tok),
    )
    trainer.train()
    train_seconds = round(time.time() - t0, 1)

    preds = trainer.predict(dtest)
    y_true = np.array(preds.label_ids)
    m = metrics_from(preds.predictions, y_true)

    proba = 1 / (1 + np.exp(-preds.predictions))
    pred = (proba >= THRESH).astype(int)
    per_class = f1_score(y_true, pred, average=None, zero_division=0)

    metrics = {
        "model": f"{BASE} fine-tuned 3 epochs (multi-label, BCE)",
        "threshold": THRESH,
        "train_seconds": train_seconds,
        **m,
        "per_class_f1": {labels[i]: round(float(per_class[i]), 4) for i in range(N_LABELS)},
        "log_history": trainer.state.log_history,
    }
    (EVAL / "emotion_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    trainer.save_model(str(OUT))
    tok.save_pretrained(str(OUT))
    print(json.dumps(m, indent=2))
    print("saved to", OUT)


if __name__ == "__main__":
    main()
