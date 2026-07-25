"""
Step 6: QLoRA fine-tune of Llama 3.1 8B Instruct for the therapy companion.

Technique
---------
- Base model loaded pre-quantized in 4-bit NF4 (bitsandbytes) — fits an 8GB
  RTX 3070 with LoRA adapters (r=16) on all attention + MLP projections.
- Assistant-only loss: labels are masked so the model is only trained on the
  supporter/counselor turns, never on user turns or the system prompt.
- Sequence packing: tokenized conversations are greedily packed into
  1024-token blocks (~3-4x throughput vs padding).
- Paged 8-bit AdamW + gradient checkpointing to keep VRAM under 8GB.

Outputs: models/qlora-adapter/  +  logs/train_log.jsonl (loss curve for the artifact)
"""
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.checkpoint import checkpoint as ckpt
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
LOGS = ROOT / "logs"

# Two trainable targets, selected with HAVEN_SIZE=3b|8b (default 3b):
#   3b — Llama 3.2 3B: fits 8GB VRAM with headroom, seq 1024, ~hours.
#   8b — Llama 3.1 8B: max quality, seq 512 + chunked CE, VERY slow on 8GB
#        (partial spill into system RAM) — background/overnight+ runs only.
SIZE = os.environ.get("HAVEN_SIZE", "3b").lower()
CONFIGS = {
    "3b": {"base": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit", "max_len": 1024},
    "8b": {"base": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "max_len": 512},
}
BASE = CONFIGS[SIZE]["base"]
MAX_LEN = CONFIGS[SIZE]["max_len"]
ADAPTER_OUT = ROOT / "models" / f"qlora-adapter-{SIZE}"
CKPT = ROOT / "models" / f"qlora-ckpt-{SIZE}"
TOKENIZED_CACHE = DATA / f"tokenized_packed_{MAX_LEN}"
TRAIN_LOG = LOGS / f"train_log_{SIZE}.jsonl"
EPOCHS = 2
random.seed(42)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def render_ids(tok, messages, gen=False):
    """apply_chat_template -> flat list[int], robust to transformers 4/5
    return-type differences (list, nested list, or BatchEncoding)."""
    out = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=gen, return_dict=False
    )
    if hasattr(out, "input_ids"):
        out = out.input_ids
    if isinstance(out, dict):
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return list(out)


def tokenize_with_assistant_mask(tok, messages):
    """Tokenize a chat and build labels that are -100 everywhere except
    assistant tokens. Uses incremental prefix rendering, which is consistent
    for the Llama 3.1 chat template."""
    full = render_ids(tok, messages)
    labels = [-100] * len(full)
    for k, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        a = len(render_ids(tok, messages[:k], gen=True))
        b = len(render_ids(tok, messages[: k + 1]))
        if a >= len(full):
            break
        b = min(b, len(full))
        labels[a:b] = full[a:b]
    return full, labels


def window_conversation(messages, tok, max_len):
    """Split a long conversation into overlapping windows that each fit
    max_len tokens and end on an assistant turn. The system prompt heads
    every window; consecutive windows overlap by two turns for continuity."""
    system, turns = messages[0], messages[1:]
    windows, start = [], 0
    while start < len(turns):
        end = start + 1
        best = None
        while end <= len(turns):
            cand = [system] + turns[start:end]
            if cand[-1]["role"] == "assistant":
                n = len(render_ids(tok, cand))
                if n <= max_len:
                    best = end
                elif best is not None:
                    break
            end += 1
        if best is None:
            # single oversized exchange: hard-truncate this one pair
            windows.append([system] + turns[start:start + 2])
            start += 2
        else:
            windows.append([system] + turns[start:best])
            if best >= len(turns):
                break
            start = max(best - 2, start + 1)  # 2-turn overlap
    return windows


def build_packed_dataset(tok, samples):
    """Tokenize all conversations (windowing long ones), then greedily pack
    into MAX_LEN blocks."""
    seqs = []
    skipped_no_target = 0
    n_windows = 0
    for s in samples:
        convs = [s["messages"]]
        if len(render_ids(tok, s["messages"])) > MAX_LEN:
            convs = window_conversation(s["messages"], tok, MAX_LEN)
            n_windows += len(convs) - 1
        for messages in convs:
            ids, labels = tokenize_with_assistant_mask(tok, messages)
            if len(ids) > MAX_LEN:
                ids, labels = ids[:MAX_LEN], labels[:MAX_LEN]
            if all(l == -100 for l in labels):
                skipped_no_target += 1
                continue
            seqs.append((ids, labels))
    print(f"windowing added {n_windows} extra samples from long conversations")
    random.shuffle(seqs)

    blocks = []
    cur_ids, cur_labels = [], []
    for ids, labels in seqs:
        if len(cur_ids) + len(ids) > MAX_LEN and cur_ids:
            blocks.append((cur_ids, cur_labels))
            cur_ids, cur_labels = [], []
        cur_ids.extend(ids)
        cur_labels.extend(labels)
    if cur_ids:
        blocks.append((cur_ids, cur_labels))

    pad = tok.pad_token_id
    rows = []
    for ids, labels in blocks:
        attn = [1] * len(ids)
        while len(ids) < MAX_LEN:
            ids.append(pad)
            labels.append(-100)
            attn.append(0)
        rows.append({"input_ids": ids, "labels": labels, "attention_mask": attn})
    print(f"packed {len(seqs)} conversations into {len(blocks)} blocks "
          f"of {MAX_LEN} tokens ({skipped_no_target} skipped, no assistant tokens)")
    if not blocks:
        raise RuntimeError(
            "packing produced 0 blocks — chat-template handling is broken; refusing to continue")
    return Dataset.from_list(rows), len(seqs), len(blocks)


class ChunkedLossTrainer(Trainer):
    """Computes cross-entropy over the 128k-token vocabulary in 128-token
    slices under activation checkpointing, so the full [seq, vocab] logits
    tensor (and its gradient) never materializes. On an 8GB card this is the
    difference between training and thrashing into system RAM."""

    LOGIT_CHUNK = 128

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        base_lm = model.base_model.model  # LlamaForCausalLM (LoRA modules injected)
        hidden = base_lm.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        ).last_hidden_state  # [1, L, H]
        lm_head = base_lm.lm_head

        L = hidden.shape[1]
        shift_labels = labels[:, 1:]
        n_items = (shift_labels != -100).sum()
        loss_sum = hidden.new_zeros((), dtype=torch.float32)

        def chunk_ce(h_chunk, y_chunk):
            logits = lm_head(h_chunk).float()
            return F.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                y_chunk.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )

        for s in range(0, L - 1, self.LOGIT_CHUNK):
            e = min(s + self.LOGIT_CHUNK, L - 1)
            y = shift_labels[:, s:e]
            if (y != -100).any():
                loss_sum = loss_sum + ckpt(
                    chunk_ce, hidden[:, s:e], y, use_reentrant=False
                )

        # Normalize by num_items_in_batch (total target tokens across ALL
        # gradient-accumulation micro-batches) when the Trainer provides it —
        # otherwise micro-batch losses sum to ~16x the true mean and every
        # update slams into the gradient clip.
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(loss_sum.device)
                if torch.is_tensor(num_items_in_batch)
                else torch.tensor(float(num_items_in_batch), device=loss_sum.device)
            )
        else:
            denom = torch.clamp(n_items, min=1)
        loss = loss_sum / torch.clamp(denom, min=1)
        return (loss, None) if return_outputs else loss


class JsonlLogger(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        entry = {"step": state.global_step, "epoch": round(state.epoch or 0, 3),
                 "time": time.time(), **{k: v for k, v in logs.items()}}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    print("GPU:", torch.cuda.get_device_name(0))
    print(f"target: {SIZE} -> {BASE} (seq {MAX_LEN})")

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"

    if TOKENIZED_CACHE.exists():
        print("loading tokenized cache ...")
        train_ds = Dataset.load_from_disk(str(TOKENIZED_CACHE / "train"))
        val_ds = Dataset.load_from_disk(str(TOKENIZED_CACHE / "val"))
    else:
        train_ds, n_convs, n_blocks = build_packed_dataset(
            tok, load_jsonl(DATA / "train.jsonl"))
        val_samples = load_jsonl(DATA / "val.jsonl")
        val_ds, _, _ = build_packed_dataset(tok, random.sample(val_samples, 200))
        TOKENIZED_CACHE.mkdir(parents=True, exist_ok=True)
        train_ds.save_to_disk(str(TOKENIZED_CACHE / "train"))
        val_ds.save_to_disk(str(TOKENIZED_CACHE / "val"))

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        quantization_config=bnb,
        device_map={"": 0},
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(CKPT),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=5,
        eval_strategy="no",  # val loss measured post-hoc by eval_llm.py (memory headroom)
        per_device_eval_batch_size=1,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to=[],
        dataloader_num_workers=0,
        max_grad_norm=0.3,
    )

    torch.cuda.empty_cache()
    trainer = ChunkedLossTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        callbacks=[JsonlLogger(TRAIN_LOG)],
    )

    resume = any(CKPT.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume)

    ADAPTER_OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_OUT))
    tok.save_pretrained(str(ADAPTER_OUT))
    print("adapter saved to", ADAPTER_OUT)


if __name__ == "__main__":
    main()
