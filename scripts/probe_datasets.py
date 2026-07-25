"""Probe candidate Hugging Face datasets: print splits, columns, samples."""
import json

from datasets import load_dataset

CANDIDATES = {
    "counseling": [
        "Amod/mental_health_counseling_conversations",
    ],
    "esconv": [
        "thu-coai/esconv",
        "heegyu/esconv",
        "leileqi/ESConv",
    ],
    "empathetic": [
        "Estwld/empathetic_dialogues_llm",
        "facebook/empathetic_dialogues",
        "bdotloh/empathetic-dialogues-contexts",
    ],
    "goemotions": [
        "google-research-datasets/go_emotions",
    ],
}


def trunc(obj, n=700):
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s[:n] + ("..." if len(s) > n else "")


for key, repos in CANDIDATES.items():
    for repo in repos:
        try:
            if key == "goemotions":
                ds = load_dataset(repo, "simplified")
            else:
                ds = load_dataset(repo)
            print(f"\n=== OK [{key}] {repo}")
            for split in ds:
                d = ds[split]
                print(f"  split={split} rows={d.num_rows} cols={d.column_names}")
                print(f"  sample0: {trunc(d[0])}")
                if d.num_rows > 1:
                    print(f"  sample1: {trunc(d[1], 300)}")
            break
        except Exception as e:  # noqa: BLE001
            print(f"\n--- FAIL [{key}] {repo}: {str(e)[:300]}")
