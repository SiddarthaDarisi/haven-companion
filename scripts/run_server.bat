@echo off
cd /d E:\Projects\therapy-bot
set HAVEN_SIZE=3b
.venv\Scripts\python.exe app\server.py > logs\server.log 2>&1
