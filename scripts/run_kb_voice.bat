@echo off
cd /d E:\Projects\therapy-bot
del logs\kb_done.flag 2>nul
uv pip install --python .venv\Scripts\python.exe faster-whisper kokoro-onnx soundfile python-multipart > logs\install_voice.log 2>&1
.venv\Scripts\python.exe scripts\setup_voice.py > logs\setup_voice.log 2>&1
.venv\Scripts\python.exe scripts\build_kb.py > logs\build_kb.log 2>&1
echo DONE > logs\kb_voice_done.flag
