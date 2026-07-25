@echo off
cd /d E:\Projects\therapy-bot
.venv\Scripts\python.exe scripts\build_kb.py > logs\build_kb2.log 2>&1
echo DONE > logs\kb2_done.flag
