@echo off
cd /d E:\Projects\haven-ml-pipeline
call npm run build > E:\Projects\therapy-bot\logs\npm_artifact2.log 2>&1
echo DONE > E:\Projects\therapy-bot\logs\artifact_build2.flag
