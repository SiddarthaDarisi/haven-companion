@echo off
cd /d E:\Projects\therapy-bot\scripts
set HAVEN_SIZE=3b
set GREEDY=1
..\.venv\Scripts\python.exe eval_safety_patch.py > ..\logs\eval_final.log 2>&1
echo DONE > ..\logs\eval_final_done.flag
cd ..
set GREEDY=
set HAVEN_SIZE=8b
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv\Scripts\python.exe scripts\train_qlora.py > logs\train_qlora_8b.log 2>&1
echo DONE > logs\qlora_8b_done.flag
