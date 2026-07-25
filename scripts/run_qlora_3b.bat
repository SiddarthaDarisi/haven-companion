@echo off
cd /d E:\Projects\therapy-bot
set HAVEN_SIZE=3b
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv\Scripts\python.exe scripts\train_qlora.py > logs\train_qlora_3b.log 2>&1
echo DONE > logs\qlora_3b_done.flag
