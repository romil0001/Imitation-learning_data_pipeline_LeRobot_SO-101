@echo off
setlocal
cd /d "%~dp0\.."
REM No Windows Admin needed. Omen dials OUT to the Mac broker.
if "%MAC_BROKER%"=="" set "MAC_BROKER=http://192.168.0.120:8766"
if "%OMEN_REPO%"=="" set "OMEN_REPO=%cd%"

where conda >nul 2>&1
if not errorlevel 1 (
  call conda activate omen-d405 2>nul
)

echo Omen remote agent
echo   broker: %MAC_BROKER%
echo   cwd:    %OMEN_REPO%
echo Keep this window open. On Mac run: python scripts/omen_broker.py
echo Then: python scripts/omen_run.py "git status"
python omen\remote_agent.py --mac "%MAC_BROKER%" --cwd "%OMEN_REPO%"
pause
