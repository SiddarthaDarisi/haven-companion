@echo off
cd /d E:\Projects\therapy-bot
uv pip install --python .venv\Scripts\python.exe sentence-transformers requests > logs\install_kb.log 2>&1
.venv\Scripts\python.exe scripts\build_kb.py > logs\build_kb.log 2>&1
echo DONE > logs\kb_done.flag
