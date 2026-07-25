@echo off
cd /d E:\Projects\therapy-bot
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv\Scripts\python.exe scripts\train_qlora.py > logs\train_qlora.log 2>&1
echo DONE > logs\qlora_done.flag
