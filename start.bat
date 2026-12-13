@echo off
rem NextPitch: start the server and open the browser. Close this window to stop.
title NextPitch server
cd /d "%~dp0"
set PYTHONUTF8=1
start "" /min powershell -NoProfile -Command "for($i=0;$i -lt 60;$i++){try{Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/ -TimeoutSec 2 | Out-Null; Start-Process http://127.0.0.1:8000/; break}catch{Start-Sleep 1}}"
.venv\Scripts\python.exe server.py
pause
