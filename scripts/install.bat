@echo off
cd /d E:\Projects\therapy-bot
set UV_LINK_MODE=copy
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126 > logs\install_torch.log 2>&1
uv pip install --python .venv\Scripts\python.exe transformers accelerate peft bitsandbytes sentencepiece protobuf fastapi uvicorn > logs\install_ml.log 2>&1
echo DONE > logs\install_done.flag
