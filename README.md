# Haven — a local AI therapy companion

A private, fully local mental-wellness companion built as an end-to-end
machine-learning project: QLoRA fine-tunes of **Llama** (3.2 3B shipped in the
app, with a 3.1 8B fine-tune alongside as the quality ceiling) on
real emotional-support conversations, a **DistilRoBERTa emotion classifier**
(28 emotions) scoring every message, a rule-guaranteed **crisis-safety layer**,
and **longitudinal memory** via end-of-session summaries — all running on one
RTX 3070 laptop GPU (8 GB VRAM).

> Haven is a portfolio project, not a medical device. If you are struggling,
> call or text **988**, text HOME to **741741**, or call **911**.

## The ML pipeline (in order)

| Step | Script | Output |
|---|---|---|
| 1-2. Collect + clean data | `scripts/data_prep.py` | `data/processed/*.jsonl`, `eda/stats.json` |
| 3. Probe raw schemas | `scripts/probe_datasets.py` | `logs/probe.log` |
| 4. Baseline (model selection) | `scripts/baseline_emotion.py` | `eval/emotion_baseline_metrics.json` |
| 5. Train emotion classifier | `scripts/train_emotion.py` | `models/emotion-distilroberta/`, `eval/emotion_metrics.json` |
| 6. QLoRA fine-tune (LLM) | `scripts/train_qlora.py` | `models/qlora-adapter/`, `logs/train_log.jsonl` |
| 7. Evaluate base vs fine-tuned | `scripts/eval_llm.py` | `eval/llm_eval.json`, `eval/llm_samples.json` |
| 8. Deploy | `app/server.py` + `web/` | local app on http://localhost:3005 |

## Data

- **EmpatheticDialogues** (Rashkin et al. 2019) — 24.8k emotion-grounded conversations (train capped at 8k)
- **ESConv** (Liu et al. 2021) — 1.3k support dialogues with per-turn strategy annotations
- **CounselChat-style corpus** (`Amod/mental_health_counseling_conversations`) — 3.5k therapist-written answers (42% were exact duplicates; removed)
- **Hand-written safety set** — crisis + boundary examples, oversampled in training, held-out eval
- **GoEmotions** (Demszky et al. 2020) — 54k texts, 28 labels, for the classifier only

Final SFT corpus: **10,752 conversations / ~3.2M training tokens**, val 695 / test 696.

## Training setup (fits in 8 GB)

4-bit NF4 base weights → LoRA r=16 on all attention + MLP projections
(~0.5% params trainable) → assistant-only loss masking → 1,024-token packed
blocks → batch 1 × grad-accum 16 → paged 8-bit AdamW, lr 2e-4 cosine,
2 epochs, gradient checkpointing.

## Run it

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe transformers accelerate peft bitsandbytes datasets pandas scikit-learn fastapi uvicorn

.venv\Scripts\python.exe scripts\data_prep.py
.venv\Scripts\python.exe scripts\baseline_emotion.py
.venv\Scripts\python.exe scripts\train_emotion.py     # ~10 min
.venv\Scripts\python.exe scripts\train_qlora.py       # hours — close GPU-hungry apps first
.venv\Scripts\python.exe scripts\eval_llm.py

# the app (two terminals):
.venv\Scripts\python.exe app\server.py                # FastAPI on :8008
cd web && npm install && npm run dev                  # UI on :3005
```

The build is documented step-by-step (with every real number) in the companion
artifact site: **haven-ml-pipeline**.
