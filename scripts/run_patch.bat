@echo off
cd /d E:\Projects\therapy-bot
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set HAVEN_SIZE=3b
cd scripts
..\.venv\Scripts\python.exe train_safety_patch.py > ..\logs\patch.log 2>&1
..\.venv\Scripts\python.exe eval_safety_patch.py > ..\logs\eval_patch.log 2>&1
cd ..
echo DONE > logs\patch_done.flag
set HAVEN_SIZE=8b
.venv\Scripts\python.exe scripts\train_qlora.py > logs\train_qlora_8b.log 2>&1
echo DONE > logs\qlora_8b_done.flag
