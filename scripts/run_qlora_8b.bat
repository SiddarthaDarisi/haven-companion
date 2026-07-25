@echo off
REM Background 8B run (~40h on this GPU) — launch AFTER the demo/video,
REM when the GPU is otherwise idle. The app switches to it by setting
REM HAVEN_SIZE=8b before starting app\server.py once this completes.
cd /d E:\Projects\therapy-bot
set HAVEN_SIZE=8b
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv\Scripts\python.exe scripts\train_qlora.py > logs\train_qlora_8b.log 2>&1
echo DONE > logs\qlora_8b_done.flag
