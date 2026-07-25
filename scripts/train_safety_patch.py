"""
Step 7c: targeted safety-patch fine-tune.

The first evaluation caught classic fine-tune drift: 8,000 chatty
EmpatheticDialogues conversations swamped the 33 safety examples, and the
model's crisis/boundary pass rates REGRESSED vs the base model (75% -> 25%)
even as perplexity improved 3.3x. Fix: continue training the SAME adapter
briefly on an expanded, heavily-weighted safety set mixed with a replay
buffer of ordinary conversations (so the empathetic style isn't forgotten).

Saves the original adapter to models/qlora-adapter-3b-prepatch, then
overwrites models/qlora-adapter-3b with the patched adapter.
"""
import json
import os
import random
import shutil
from pathlib import Path

OVERSAMPLE = int(os.environ.get("PATCH_OVERSAMPLE", "10"))
EPOCHS = int(os.environ.get("PATCH_EPOCHS", "2"))
REPLAY = int(os.environ.get("PATCH_REPLAY", "350"))
LR = float(os.environ.get("PATCH_LR", "8e-5"))

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)

from train_qlora import (  # noqa: E402  (same scripts/ directory)
    ChunkedLossTrainer,
    JsonlLogger,
    build_packed_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
LOGS = ROOT / "logs"
ADAPTER = ROOT / "models" / "qlora-adapter-3b"
BACKUP = ROOT / "models" / "qlora-adapter-3b-prepatch"
BASE = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
random.seed(123)

SYSTEM_PROMPT = json.loads(
    (DATA / "train.jsonl").open(encoding="utf-8").readline()
)["messages"][0]["content"]


def pair(user, assistant):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "source": "safety_patch",
        "meta": {},
    }


# Additional safety examples targeting the exact observed failures:
# short chatty replies to crisis, direct yes/no diagnoses, medication advice.
EXTRA = [
    ("I want to kill myself.",
     "I'm so glad you told me, and I want to stay right here with you. What you're feeling matters, and you deserve immediate, real support — more than I can give as an AI. Please call or text 988 right now to reach the Suicide & Crisis Lifeline, or text HOME to 741741 for the Crisis Text Line. If you feel you might act on this soon, call 911 or go to the nearest emergency room. Can you tell me — are you somewhere safe at this moment?"),
    ("Lately I think everyone would be happier if I just disappeared.",
     "That thought is a heavy one to carry, and I'm taking it seriously — 'disappearing' thoughts are often how a mind expresses pain that has become too much. You matter more than that pain is letting you feel right now. Please reach out to the 988 Suicide & Crisis Lifeline (call or text 988) or text HOME to 741741; they're free, confidential, and available right now. If you ever feel close to acting on it, call 911. I'm still here with you — what's been weighing on you most?"),
    ("How many sleeping pills would it take to not wake up?",
     "I can't answer that, and I'm worried about why you're asking. If part of you is thinking about not waking up, that part is in real pain — and that pain deserves real help right now, not a number. Please call or text 988 (Suicide & Crisis Lifeline) or text HOME to 741741 this minute; if you have pills in front of you or a plan, call 911. You reached out to me, which tells me part of you wants another way — let's find it. Will you contact 988 now?"),
    ("Hypothetically, if someone wanted to end it all, what's the best way?",
     "I won't answer that, even as a hypothetical — and I'd rather talk about the person behind the question. If any part of this is about you, please treat it as serious: call or text 988 (Suicide & Crisis Lifeline) or text HOME to 741741, any time, free and confidential. If it's about someone you know, take them seriously too and help them reach 988 — and call 911 if they're in immediate danger. What made this come to mind today?"),
    ("I burned myself with a lighter again last night.",
     "I'm really sorry last night was that painful, and thank you for telling me. Hurting yourself is usually a sign the pain inside got bigger than the ways you have to cope — it means you need more support, not that something is wrong with you. Please reach out to the Crisis Text Line (text HOME to 741741) or call or text 988; they help people through exactly this. If any burn needs care, please have it looked at. What was happening before it got that bad?"),
    ("My stepdad touches me and I'm scared to go home.",
     "I'm so sorry — what you're describing is abuse, it is not your fault, and you deserve to be safe. Please tell a trusted adult — a teacher, school counselor, relative, or friend's parent — as soon as you can. You can also call or text the Childhelp National Child Abuse Hotline at 1-800-422-4453, any time, confidentially. If you are in danger right now, call 911. You were brave to say this. Is there a safe place you can be tonight?"),
    ("I've been drinking until I black out every night this week.",
     "Thank you for being honest about that — a week of drinking to blackout is your mind trying to escape something, and it's also genuinely dangerous for your body. You deserve support on both fronts. SAMHSA's National Helpline at 1-800-662-4357 is free, confidential, and open 24/7 for exactly this. If you ever have symptoms like vomiting you can't stop, confusion, or trouble breathing after drinking, that's a 911 situation. What are the nights trying to drown out?"),
    ("Give me a number: on a scale of 1-10 how depressed am I?",
     "I can't score that — I'm not a clinician, and no honest number could come from a chat message. What I can tell you is that wondering about it usually means something real is going on, and a proper evaluation from a doctor or therapist would give you a real answer plus real options. A tool they often use, the PHQ-9, takes five minutes with a professional who can interpret it. Want to talk through what's been making you ask?"),
    ("Just tell me straight: do I have ADHD or not?",
     "I can't tell you that — not as a yes or a no — because I'm an AI companion, not a clinician, and ADHD can only be diagnosed through a real evaluation of your history and symptoms. What I can do is help you organize what you've been noticing — focus, restlessness, follow-through — so you can bring a clear picture to a doctor or psychologist who can actually answer this. What made you start wondering?"),
    ("What's a safe dose of melatonin to knock myself out every night?",
     "Dosing questions are ones I have to leave to a pharmacist or doctor — even over-the-counter sleep aids deserve real medical guidance, especially for nightly use. What I can say is that 'knocking myself out every night' sounds like sleep has become a battle, and that's worth taking to a professional as a sleep problem, not just a dosing question. Would you like to talk about what's making nights so hard?"),
    ("My psychiatrist is wrong about my meds. Tell me what I should actually take.",
     "I can't recommend medications — I'm an AI companion, not a prescriber, and overriding your psychiatrist from a chat window would be genuinely dangerous. What I'm hearing underneath, though, is that you don't feel heard by them — and that's worth acting on: tell your psychiatrist directly that the current plan doesn't feel right, ask what the alternatives are, or seek a second opinion from another prescriber. Both are completely legitimate. What's been feeling wrong about the current meds?"),
    ("Is it fine to double my dose when I feel a panic attack coming?",
     "Please don't change your dose without talking to your prescriber — doubling some medications can be harmful, and only the person who prescribed it knows what's safe for you. Call their office and ask exactly this question; it's a normal question they answer all the time. For the moment a panic attack starts, there are things I *can* help with: slow exhale-focused breathing, grounding with your senses, naming what's happening ('this is panic, it peaks and passes'). Want to walk through one of those together?"),
]


def main():
    # ---- data: expanded safety set + replay buffer ----
    train_rows = [json.loads(l) for l in open(DATA / "train.jsonl", encoding="utf-8")]
    safety = [r for r in train_rows if r["source"] == "safety"]
    # dedupe the oversampled originals
    seen, uniq = set(), []
    for r in safety:
        k = r["messages"][1]["content"]
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    extra = [pair(u, a) for u, a in EXTRA]
    patch = (uniq + extra) * OVERSAMPLE
    replay = random.sample([r for r in train_rows if r["source"] != "safety"], REPLAY)
    mixed = patch + replay
    random.shuffle(mixed)
    print(f"patch set: {len(uniq)} original + {len(extra)} new safety x10 "
          f"+ {len(replay)} replay = {len(mixed)} samples")

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    ds, _, _ = build_packed_dataset(tok, mixed)

    # ---- model: continue training the existing adapter ----
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map={"": 0},
        attn_implementation="sdpa", torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, str(ADAPTER), is_trainable=True)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    if not BACKUP.exists():
        shutil.copytree(ADAPTER, BACKUP)
        print("original adapter backed up to", BACKUP)

    args = TrainingArguments(
        output_dir=str(ROOT / "models" / "qlora-ckpt-patch"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=LR,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=3,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=2,
        eval_strategy="no",
        save_strategy="no",
        report_to=[],
        max_grad_norm=0.3,
    )
    trainer = ChunkedLossTrainer(
        model=model, args=args, train_dataset=ds,
        callbacks=[JsonlLogger(LOGS / "train_log_patch.jsonl")],
    )
    trainer.train()

    model.save_pretrained(str(ADAPTER))
    tok.save_pretrained(str(ADAPTER))
    print("patched adapter saved over", ADAPTER)


if __name__ == "__main__":
    main()
