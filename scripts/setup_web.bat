@echo off
cd /d E:\Projects\therapy-bot\web
call npm install > ..\logs\npm_web.log 2>&1
call npm run build >> ..\logs\npm_web.log 2>&1
cd /d E:\Projects\haven-ml-pipeline
call npm install > E:\Projects\therapy-bot\logs\npm_artifact.log 2>&1
call npm run build >> E:\Projects\therapy-bot\logs\npm_artifact.log 2>&1
echo DONE > E:\Projects\therapy-bot\logs\web_done.flag
