@echo off
cd /d E:\Projects\therapy-bot
.venv\Scripts\python.exe scripts\train_emotion.py > logs\train_emotion.log 2>&1
echo DONE > logs\emotion_done.flag
