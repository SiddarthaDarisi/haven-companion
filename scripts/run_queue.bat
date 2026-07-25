@echo off
cd /d E:\Projects\therapy-bot
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set HAVEN_SIZE=3b
.venv\Scripts\python.exe scripts\train_qlora.py > logs\train_qlora_3b.log 2>&1
echo DONE > logs\qlora_3b_done.flag
.venv\Scripts\python.exe scripts\eval_llm.py > logs\eval_3b.log 2>&1
echo DONE > logs\eval_3b_done.flag
set HAVEN_SIZE=8b
.venv\Scripts\python.exe scripts\train_qlora.py > logs\train_qlora_8b.log 2>&1
echo DONE > logs\qlora_8b_done.flag
