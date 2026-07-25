"""Download the Kokoro TTS model files (one-time, ~340MB total)."""
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
KOKORO = ROOT / "models" / "kokoro"
KOKORO.mkdir(parents=True, exist_ok=True)

FILES = [
    ("kokoro-v1.0.onnx",
     "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"),
    ("voices-v1.0.bin",
     "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"),
]

for name, url in FILES:
    dest = KOKORO / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"already have {name}")
        continue
    print(f"downloading {name} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    print(f"  {name}: {dest.stat().st_size / 1e6:.1f} MB")

print("voice models ready.")
