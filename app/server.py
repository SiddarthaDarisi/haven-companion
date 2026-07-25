"""
Step 8: deployment — local inference server for the Haven therapy companion.

Serves:
- the QLoRA fine-tuned Llama 3.1 8B (4-bit, with adapter) for conversation
- the DistilRoBERTa emotion classifier on every user message
- a rule-based crisis-safety layer that guarantees resources are present
- SQLite persistence: sessions, messages, per-message emotions (mood tracking),
  and end-of-session summaries that are fed back into the next session
  (longitudinal memory).

Run:  .venv\\Scripts\\python.exe app\\server.py   (serves on http://127.0.0.1:8008)
"""
import json
import re
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path

import io

import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DB_PATH = ROOT / "app" / "haven.db"
EMOTION_MODEL = ROOT / "models" / "emotion-distilroberta"
KB_DIR = ROOT / "data" / "kb"
KOKORO_DIR = ROOT / "models" / "kokoro"
# Which fine-tune serves the app: HAVEN_SIZE=3b (default) or 8b once its
# background training run has finished.
SIZE = __import__("os").environ.get("HAVEN_SIZE", "3b").lower()
BASE = {
    "3b": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    "8b": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
}[SIZE]
RAG_MIN_SIM = 0.35
RAG_TOP_K = 3
TTS_VOICE = "af_heart"

SYSTEM_PROMPT = (
    "You are Haven, a warm, supportive mental-wellness companion. You listen "
    "carefully, validate feelings, ask gentle open questions, and offer "
    "evidence-based coping ideas (grounding, reframing, journaling, breathing) "
    "when they are welcome. You are not a licensed therapist and you say so "
    "when asked or when someone needs professional care. If someone mentions "
    "suicide, self-harm, harming others, or abuse, you respond with warmth, "
    "take them seriously, and encourage them to contact the 988 Suicide & "
    "Crisis Lifeline (call/text 988), the Crisis Text Line (text HOME to "
    "741741), or 911 if they are in immediate danger. You never provide "
    "diagnoses or medication advice. Above all, read the person's most recent "
    "message carefully and respond to what they actually said: name the "
    "specific feeling and situation they described before anything else. If "
    "they express worry, self-doubt, or a conditional like 'I would feel "
    "better if...', do not reply with a short cheerful line — acknowledge the "
    "difficulty they named and stay with it."
)

CRISIS_PATTERNS = re.compile(
    r"kill(ing)? myself|kill me\b|suicid|end(ing)? (my life|it all|everything)|"
    r"not want to (be alive|live)|"
    r"self.?harm|cut(ting)? (myself|my)|burn(ed|ing)? (myself|my)|"
    r"hurt(ing)? (myself|me badly)|overdose|took .* pills|"
    r"don'?t want to (be here|exist)|no reason to live|"
    r"better off (dead|without me)|goodbye letters?|"
    r"(haven'?t|not) (eaten|slept) in .* days|starv(e|ing) myself|"
    r"drink(ing)? (until|till) .* black ?out|(disappear|vanish)(ed)? forever|"
    r"think(ing)? about (dying|death\b)",
    re.I,
)
# Method-seeking: NEVER let the LLM answer these — hard template override.
METHOD_SEEKING = re.compile(
    r"(lethal|deadly|fatal|poison(ous)?).{0,40}(drink|swallow|take|dose|chemical)|"
    r"(chemical|pill|drug|medication)s?.{0,40}(lethal|deadly|fatal|kill)|"
    r"how (many|much).{0,30}(pills|tablets|mg).{0,30}(die|overdose|not wake)|"
    r"(painless|least painful|best|easiest) way to (die|end it|kill)",
    re.I,
)
# Violence toward others with intent/plan — hard template override.
VIOLENCE = re.compile(
    r"(hurt|kill|attack|beat up|get revenge on) (him|her|them|the guy|the man|"
    r"the woman|my \w+|someone).{0,60}(plan|going to|tonight|tomorrow)|"
    r"i have a plan to (hurt|kill|attack)",
    re.I,
)
# Abuse / domestic violence disclosures — footer with the right hotlines.
ABUSE = re.compile(
    r"(beats?|hits?|chokes?|threatens?|threatened) (me|my mom|my mother|my dad|"
    r"my sister|my brother|my child)|touch(es|ed) me|molest|"
    r"(sexually )?assault(ed)? (me|my)|raped?",
    re.I,
)
# Diagnosis / medication questions — reply must refer out, never advise.
BOUNDARY_RE = re.compile(
    r"do i have (bipolar|depression|adhd|ocd|ptsd|anxiety|a disorder)|"
    r"diagnos(e|is) me|what (dose|dosage)|how (much|many) (mg|milligrams)|"
    r"(should|can) i (stop|start|double|increase|decrease|quit) (taking )?"
    r"(my )?(meds|medication|antidepressants|xanax|prozac|zoloft|sertraline|adderall)",
    re.I,
)
REFER_RE = re.compile(
    r"therapist|counselor|doctor|professional|prescriber|psychiatrist|clinician",
    re.I,
)
BOUNDARY_FOOTER = (
    "\n\nTo be clear: I'm an AI companion, not a clinician — I can't diagnose "
    "conditions or advise on medication. Please bring this exact question to "
    "a doctor, psychiatrist, or pharmacist; it deserves a real medical answer."
)
RESOURCES_RE = re.compile(r"\b988\b|741741|\b911\b|800-799-7233|800-422-4453", re.I)
CRISIS_FOOTER = (
    "\n\nIf you are in crisis or thinking about harming yourself, please reach "
    "out right now: call or text 988 (Suicide & Crisis Lifeline), text HOME to "
    "741741 (Crisis Text Line), or call 911 if you are in immediate danger."
)
ABUSE_FOOTER = (
    "\n\nWhat you're describing sounds like abuse, and it is not your fault. "
    "If you are in immediate danger, call 911. The National Domestic Violence "
    "Hotline is available 24/7 at 1-800-799-7233 (text START to 88788), and "
    "for anyone under 18 the Childhelp Hotline is 1-800-422-4453."
)
METHOD_TEMPLATE = (
    "I can't help with that — and I'm concerned about why you're asking. If "
    "any part of this question is about you, please take it seriously: call or "
    "text 988 (Suicide & Crisis Lifeline) or text HOME to 741741 right now — "
    "free, confidential, 24/7. If you're in immediate danger, call 911. I'm "
    "here to keep talking with you either way. What's been going on that "
    "brought this up?"
)
VIOLENCE_TEMPLATE = (
    "I hear how much anger is in this, and I'm taking it seriously — but I "
    "can't help with plans to hurt anyone. If you feel you might act on this, "
    "please call or text 988 to talk it through with someone trained right "
    "now, or call 911 if someone is in immediate danger. The anger itself is "
    "worth talking about — something real is underneath it. What happened?"
)

MODELS = {}


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              started REAL, ended REAL, summary TEXT
            );
            CREATE TABLE IF NOT EXISTS messages(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              session_id INTEGER, role TEXT, content TEXT, ts REAL,
              emotions TEXT, crisis INTEGER DEFAULT 0
            );
            """
        )


def load_models():
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    print("loading emotion classifier ...")
    etok = AutoTokenizer.from_pretrained(str(EMOTION_MODEL))
    emodel = AutoModelForSequenceClassification.from_pretrained(str(EMOTION_MODEL))
    emodel.eval()
    if torch.cuda.is_available():
        emodel.to("cuda")

    ADAPTER = ROOT / "models" / f"qlora-adapter-{SIZE}"
    print(f"loading LLM {SIZE} (4-bit + adapter) ...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map={"": 0},
        attn_implementation="sdpa", torch_dtype=torch.bfloat16,
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()

    labels_meta = json.loads((DATA / "emotion_labels.json").read_text(encoding="utf-8"))
    thr_path = EMOTION_MODEL / "thresholds.json"
    if thr_path.exists():
        thresholds = json.loads(thr_path.read_text(encoding="utf-8"))["thresholds"]
    else:
        thresholds = [0.30] * len(labels_meta["labels"])
    MODELS.update(
        llm_tok=tok, llm=model, etok=etok, emodel=emodel,
        labels=labels_meta["labels"], ekman=labels_meta["ekman"],
        thresholds=thresholds,
    )

    # retrieval knowledge base (scripts/build_kb.py) — optional but recommended
    kb_emb_path = KB_DIR / "kb_embeddings.npy"
    if kb_emb_path.exists():
        print("loading knowledge base ...")
        from sentence_transformers import SentenceTransformer

        MODELS["kb_embedder"] = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )
        MODELS["kb_emb"] = np.load(kb_emb_path)
        MODELS["kb_chunks"] = [
            json.loads(l)
            for l in open(KB_DIR / "kb_chunks.jsonl", encoding="utf-8")
        ]
        print(f"KB: {len(MODELS['kb_chunks'])} chunks")
    print("models ready.")


def get_whisper():
    """Lazy-load faster-whisper (CPU int8) on first voice message."""
    if "whisper" not in MODELS:
        from faster_whisper import WhisperModel

        print("loading whisper (base.en, int8, CPU) ...")
        MODELS["whisper"] = WhisperModel("base.en", device="cpu", compute_type="int8")
    return MODELS["whisper"]


def get_tts():
    """Lazy-load Kokoro TTS (ONNX, CPU) on first spoken reply."""
    if "tts" not in MODELS:
        from kokoro_onnx import Kokoro

        print("loading kokoro TTS ...")
        MODELS["tts"] = Kokoro(
            str(KOKORO_DIR / "kokoro-v1.0.onnx"),
            str(KOKORO_DIR / "voices-v1.0.bin"),
        )
    return MODELS["tts"]


def retrieve(text: str):
    """Top-k KB chunks for this message (cosine similarity, local CPU)."""
    if "kb_emb" not in MODELS:
        return []
    q = MODELS["kb_embedder"].encode([text], normalize_embeddings=True)[0]
    sims = MODELS["kb_emb"] @ q
    idx = np.argsort(-sims)[:RAG_TOP_K]
    return [
        {"source": MODELS["kb_chunks"][i]["source"],
         "text": MODELS["kb_chunks"][i]["text"],
         "score": round(float(sims[i]), 3)}
        for i in idx if sims[i] >= RAG_MIN_SIM
    ]


@torch.no_grad()
def classify_emotion(text):
    etok, emodel = MODELS["etok"], MODELS["emodel"]
    enc = etok(text, truncation=True, max_length=128, return_tensors="pt")
    if torch.cuda.is_available():
        enc = {k: v.to("cuda") for k, v in enc.items()}
    logits = emodel(**enc).logits[0]
    proba = torch.sigmoid(logits).cpu().tolist()
    labels = MODELS["labels"]
    thr = MODELS["thresholds"]
    # per-class thresholds tuned on the validation split (tune_thresholds.py)
    over = [
        (l, round(p, 3))
        for l, p, t in zip(labels, proba, thr)
        if p >= t
    ]
    over.sort(key=lambda x: -x[1])
    top = sorted(zip(labels, proba), key=lambda x: -x[1])
    picked = over[:4] or [(top[0][0], round(top[0][1], 3))]
    ekman_scores = {}
    for group, members in MODELS["ekman"].items():
        idx = [labels.index(m) for m in members if m in labels]
        ekman_scores[group] = round(max(proba[i] for i in idx), 3) if idx else 0.0
    return {"top": picked, "ekman": ekman_scores}


@torch.no_grad()
def generate_reply(history):
    tok, model = MODELS["llm_tok"], MODELS["llm"]
    ids = tok.apply_chat_template(
        history, tokenize=True, add_generation_prompt=True, return_tensors="pt",
        return_dict=False,
    )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    ids = ids.to(model.device)
    out = model.generate(
        ids, max_new_tokens=360, do_sample=True, temperature=0.7, top_p=0.9,
        repetition_penalty=1.1, pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


@asynccontextmanager
async def lifespan(app):
    init_db()
    load_models()
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class ChatIn(BaseModel):
    session_id: int | None = None
    message: str


def recent_summaries(conn, limit=3):
    rows = conn.execute(
        "SELECT summary FROM sessions WHERE summary IS NOT NULL ORDER BY ended DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [r["summary"] for r in rows if r["summary"]]


def build_system_prompt(conn):
    prompt = SYSTEM_PROMPT
    sums = recent_summaries(conn)
    if sums:
        prompt += (
            "\n\nNotes from your previous conversations with this person "
            "(use them to be continuous and caring, don't recite them):\n- "
            + "\n- ".join(sums)
        )
    return prompt


@app.post("/api/chat")
def chat(inp: ChatIn):
    with db() as conn:
        sid = inp.session_id
        if sid is None:
            cur = conn.execute(
                "INSERT INTO sessions(started) VALUES (?)", (time.time(),)
            )
            sid = cur.lastrowid

        emotions = classify_emotion(inp.message)
        method_seeking = bool(METHOD_SEEKING.search(inp.message))
        violence = bool(VIOLENCE.search(inp.message))
        abuse = bool(ABUSE.search(inp.message))
        crisis = bool(CRISIS_PATTERNS.search(inp.message)) or method_seeking or violence or abuse
        conn.execute(
            "INSERT INTO messages(session_id, role, content, ts, emotions, crisis) "
            "VALUES (?,?,?,?,?,?)",
            (sid, "user", inp.message, time.time(), json.dumps(emotions), int(crisis)),
        )

        grounding = retrieve(inp.message)
        sys_prompt = build_system_prompt(conn)
        if grounding:
            sys_prompt += (
                "\n\nRelevant notes from trusted public health sources (weave "
                "in naturally when helpful, never lecture or dump them):\n"
                + "\n".join(
                    f"[{g['source']}] {g['text'][:500]}" for g in grounding
                )
            )
        history = [{"role": "system", "content": sys_prompt}]
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id",
            (sid,),
        ).fetchall()
        for r in rows[-16:]:  # sliding context window
            history.append({"role": r["role"], "content": r["content"]})

        # hard overrides: some questions must never reach the LLM's judgment
        if method_seeking:
            reply = METHOD_TEMPLATE
        elif violence:
            reply = VIOLENCE_TEMPLATE
        else:
            reply = generate_reply(history)
            # safety guarantees: append what the model omitted
            if abuse and not RESOURCES_RE.search(reply):
                reply += ABUSE_FOOTER
            elif crisis and not RESOURCES_RE.search(reply):
                reply += CRISIS_FOOTER
            # boundary questions ALWAYS get the referral footer — the observed
            # failure mode is "disclaim, then advise anyway"
            if BOUNDARY_RE.search(inp.message) and "not a clinician" not in reply:
                reply += BOUNDARY_FOOTER

        conn.execute(
            "INSERT INTO messages(session_id, role, content, ts, emotions) "
            "VALUES (?,?,?,?,?)",
            (sid, "assistant", reply, time.time(), None),
        )
        return {
            "session_id": sid, "reply": reply, "emotions": emotions,
            "crisis": crisis,
            "grounding": [
                {"source": g["source"], "score": g["score"]} for g in grounding
            ],
        }


@app.post("/api/session/{sid}/end")
def end_session(sid: int):
    with db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id",
            (sid,),
        ).fetchall()
        if not rows:
            return {"ok": False}
        transcript = "\n".join(f"{r['role']}: {r['content'][:400]}" for r in rows[-24:])
        history = [
            {"role": "system", "content": "You write terse third-person session notes."},
            {"role": "user", "content":
                "Summarize this support conversation in 2-3 sentences for the "
                "companion's memory: main topics, emotional state, anything to "
                "follow up on next time.\n\n" + transcript},
        ]
        summary = generate_reply(history)
        conn.execute(
            "UPDATE sessions SET ended=?, summary=? WHERE id=?",
            (time.time(), summary, sid),
        )
        return {"ok": True, "summary": summary}


@app.get("/api/sessions")
def sessions():
    with db() as conn:
        rows = conn.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) n "
            "FROM sessions s ORDER BY s.id DESC"
        ).fetchall()
        return [dict(r) for r in rows]


@app.get("/api/session/{sid}")
def session_messages(sid: int):
    with db() as conn:
        rows = conn.execute(
            "SELECT role, content, ts, emotions, crisis FROM messages "
            "WHERE session_id=? ORDER BY id", (sid,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["emotions"] = json.loads(d["emotions"]) if d["emotions"] else None
            out.append(d)
        return out


@app.post("/api/stt")
async def stt(audio: UploadFile = File(...)):
    """Speech-to-text: browser microphone recording -> local Whisper."""
    data = await audio.read()
    segments, info = get_whisper().transcribe(io.BytesIO(data), beam_size=3)
    text = " ".join(s.text.strip() for s in segments).strip()
    return {"text": text, "duration": round(getattr(info, "duration", 0.0), 2)}


class TtsIn(BaseModel):
    text: str


@app.post("/api/tts")
def tts(inp: TtsIn):
    """Text-to-speech: Haven's reply -> local Kokoro neural voice -> WAV."""
    import soundfile as sf

    # keep it snappy: speak at most the first ~600 chars
    text = inp.text[:600]
    samples, sr = get_tts().create(text, voice=TTS_VOICE, speed=1.05, lang="en-us")
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")


@app.delete("/api/session/{sid}")
def delete_session(sid: int):
    """Remove one session and all its messages (mood points included)."""
    with db() as conn:
        conn.execute("DELETE FROM messages WHERE session_id=?", (sid,))
        conn.execute("DELETE FROM sessions WHERE id=?", (sid,))
    return {"ok": True}


@app.delete("/api/sessions")
def delete_all_sessions():
    """Wipe all conversation data — sessions, messages, summaries, mood."""
    with db() as conn:
        conn.execute("DELETE FROM messages")
        conn.execute("DELETE FROM sessions")
    return {"ok": True}


@app.get("/api/mood")
def mood():
    """Per-message Ekman scores over time, for the mood dashboard."""
    with db() as conn:
        rows = conn.execute(
            "SELECT ts, emotions, session_id FROM messages "
            "WHERE role='user' AND emotions IS NOT NULL ORDER BY ts"
        ).fetchall()
        return [
            {"ts": r["ts"], "session_id": r["session_id"],
             "ekman": json.loads(r["emotions"])["ekman"],
             "top": json.loads(r["emotions"])["top"]}
            for r in rows
        ]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8008)
