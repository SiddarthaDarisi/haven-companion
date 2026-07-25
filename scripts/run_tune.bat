@echo off
cd /d E:\Projects\therapy-bot
.venv\Scripts\python.exe scripts\tune_thresholds.py > logs\tune.log 2>&1
echo DONE > logs\tune_done.flag
