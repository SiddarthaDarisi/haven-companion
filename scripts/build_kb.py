"""
Step 8b: build the retrieval knowledge base (RAG) for Haven.

Downloads public-domain mental-health education pages (NIMH, CDC, VA, NIH —
US federal publications are public domain), extracts the readable text,
chunks it, embeds every chunk with a local sentence-transformer, and saves a
small vector store the app searches at answer time.

Outputs:
  data/kb/kb_chunks.jsonl   (chunk text + source metadata)
  data/kb/kb_embeddings.npy (float32 [n_chunks, 384])
  data/kb/kb_meta.json      (stats for the artifact)
"""
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "data" / "kb"
KB.mkdir(parents=True, exist_ok=True)

SOURCES = [
    # ---- NIMH health topics & publications (public domain) ----
    ("NIMH — Caring for Your Mental Health",
     "https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health"),
    ("NIMH — Depression",
     "https://www.nimh.nih.gov/health/topics/depression"),
    ("NIMH — Anxiety Disorders",
     "https://www.nimh.nih.gov/health/topics/anxiety-disorders"),
    ("NIMH — Generalized Anxiety Disorder",
     "https://www.nimh.nih.gov/health/publications/generalized-anxiety-disorder-gad"),
    ("NIMH — Panic Disorder",
     "https://www.nimh.nih.gov/health/publications/panic-disorder-when-fear-overwhelms"),
    ("NIMH — Social Anxiety Disorder",
     "https://www.nimh.nih.gov/health/publications/social-anxiety-disorder-more-than-just-shyness"),
    ("NIMH — Post-Traumatic Stress Disorder",
     "https://www.nimh.nih.gov/health/topics/post-traumatic-stress-disorder-ptsd"),
    ("NIMH — I'm So Stressed Out",
     "https://www.nimh.nih.gov/health/publications/so-stressed-out-fact-sheet"),
    ("NIMH — My Mental Health: Do I Need Help?",
     "https://www.nimh.nih.gov/health/publications/my-mental-health-do-i-need-help"),
    ("NIMH — Depression in Women",
     "https://www.nimh.nih.gov/health/publications/depression-in-women"),
    ("NIMH — Men and Depression",
     "https://www.nimh.nih.gov/health/publications/men-and-depression"),
    ("NIMH — Teen Depression",
     "https://www.nimh.nih.gov/health/publications/teen-depression"),
    ("NIMH — Bipolar Disorder",
     "https://www.nimh.nih.gov/health/topics/bipolar-disorder"),
    ("NIMH — Eating Disorders",
     "https://www.nimh.nih.gov/health/topics/eating-disorders"),
    ("NIMH — Obsessive-Compulsive Disorder",
     "https://www.nimh.nih.gov/health/topics/obsessive-compulsive-disorder-ocd"),
    ("NIMH — Seasonal Affective Disorder",
     "https://www.nimh.nih.gov/health/publications/seasonal-affective-disorder"),
    ("NIMH — Chronic Illness and Mental Health",
     "https://www.nimh.nih.gov/health/publications/chronic-illness-mental-health"),
    ("NIMH — Suicide Prevention",
     "https://www.nimh.nih.gov/health/topics/suicide-prevention"),
    ("NIMH — Warning Signs of Suicide",
     "https://www.nimh.nih.gov/health/publications/warning-signs-of-suicide"),
    ("NIMH — Psychotherapies",
     "https://www.nimh.nih.gov/health/topics/psychotherapies"),
    # ---- CDC (public domain) ----
    ("CDC — Coping with Stress",
     "https://www.cdc.gov/mental-health/living-with/index.html"),
    ("CDC — About Mental Health",
     "https://www.cdc.gov/mental-health/about/index.html"),
    ("CDC — About Sleep",
     "https://www.cdc.gov/sleep/about/index.html"),
    ("CDC — Tips for Better Sleep",
     "https://www.cdc.gov/sleep/about/tips-for-better-sleep.html"),
    ("CDC — Physical Activity Benefits",
     "https://www.cdc.gov/physical-activity-basics/benefits/index.html"),
    # ---- VA National Center for PTSD (public domain) ----
    ("VA — Coping with Traumatic Stress Reactions",
     "https://www.ptsd.va.gov/gethelp/coping_stress_reactions.asp"),
    ("VA — Relaxation Skills for PTSD",
     "https://www.ptsd.va.gov/gethelp/relaxation.asp"),
    ("VA — Grounding Techniques",
     "https://www.ptsd.va.gov/gethelp/grounding.asp"),
    ("VA — Sleep Problems and PTSD",
     "https://www.ptsd.va.gov/understand/related/sleep_problems.asp"),
    ("VA — Anger and Trauma",
     "https://www.ptsd.va.gov/understand/related/anger.asp"),
    ("VA — Nightmares and PTSD",
     "https://www.ptsd.va.gov/understand/related/nightmares.asp"),
    ("VA — Very Bad Day Coping Plan",
     "https://www.ptsd.va.gov/gethelp/verybadday.asp"),
    # ---- NIH News in Health (public domain) ----
    ("NIH — Mindfulness for Your Health",
     "https://newsinhealth.nih.gov/2021/06/mindfulness-your-health"),
    ("NIH — Practicing Gratitude",
     "https://newsinhealth.nih.gov/2019/03/practicing-gratitude"),
    ("NIH — The Power of Pets",
     "https://newsinhealth.nih.gov/2018/02/power-pets"),
    ("NIH — Positive Emotions and Your Health",
     "https://newsinhealth.nih.gov/2015/08/positive-emotions-your-health"),
    ("NIH — Sound Health: Music and the Mind",
     "https://newsinhealth.nih.gov/2018/01/sound-health"),
    ("NIH — Handling Grief",
     "https://newsinhealth.nih.gov/2017/10/coping-grief"),
    # ---- MedlinePlus (public domain) ----
    ("MedlinePlus — How to Improve Mental Health",
     "https://medlineplus.gov/howtoimprovementalhealth.html"),
    ("MedlinePlus — Stress",
     "https://medlineplus.gov/stress.html"),
    ("MedlinePlus — Healthy Sleep",
     "https://medlineplus.gov/healthysleep.html"),
]

SKIP_TAGS = {"script", "style", "nav", "header", "footer", "form", "aside", "noscript"}


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip_depth = 0
        self.in_main = False

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip_depth += 1

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
        if tag in ("p", "li", "h1", "h2", "h3", "h4", "div"):
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip_depth == 0:
            self.parts.append(data)


def extract_text(html: str) -> str:
    p = TextExtractor()
    p.feed(html)
    text = "".join(p.parts)
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.split("\n")]
    # keep substantive lines only (drops menus, cookie banners, link farms)
    lines = [l for l in lines if len(l) > 60]
    return "\n".join(lines)


def chunk(text: str, source: str, size=900, overlap=150):
    chunks = []
    buf = ""
    for line in text.split("\n"):
        if len(buf) + len(line) + 1 <= size:
            buf += (" " if buf else "") + line
        else:
            if len(buf) > 200:
                chunks.append(buf)
            buf = (buf[-overlap:] + " " if overlap and len(buf) > overlap else "") + line
    if len(buf) > 200:
        chunks.append(buf)
    return [{"source": source, "text": c} for c in chunks]


def main():
    all_chunks = []
    fetched, failed = [], []
    for name, url in SOURCES:
        try:
            r = requests.get(url, timeout=30, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-US,en;q=0.9",
            })
            r.raise_for_status()
            text = extract_text(r.text)
            cs = chunk(text, name)
            if len(cs) == 0:
                failed.append((name, "no substantive text extracted"))
                continue
            all_chunks.extend(cs)
            fetched.append((name, len(cs)))
            print(f"OK  {name}: {len(cs)} chunks")
        except Exception as e:  # noqa: BLE001
            failed.append((name, str(e)[:120]))
            print(f"FAIL {name}: {str(e)[:120]}")

    if len(all_chunks) < 100:
        raise RuntimeError(f"only {len(all_chunks)} chunks fetched — check network/URLs")

    print(f"\nembedding {len(all_chunks)} chunks (CPU) ...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    emb = model.encode(
        [c["text"] for c in all_chunks],
        batch_size=64, show_progress_bar=True, normalize_embeddings=True,
    ).astype(np.float32)

    np.save(KB / "kb_embeddings.npy", emb)
    with open(KB / "kb_chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    meta = {
        "embedder": "all-MiniLM-L6-v2 (384-dim, local, CPU)",
        "n_sources_fetched": len(fetched),
        "n_sources_failed": len(failed),
        "n_chunks": len(all_chunks),
        "sources": [{"name": n, "chunks": k} for n, k in fetched],
        "failures": [{"name": n, "error": e} for n, e in failed],
    }
    (KB / "kb_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("n_sources_fetched", "n_chunks")}, indent=2))


if __name__ == "__main__":
    main()
