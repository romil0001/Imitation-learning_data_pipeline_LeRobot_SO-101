@echo off
REM GitHub SSH key setup — no Admin required (OpenSSH client only).
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_github_ssh.ps1"
echo.
echo Add the printed public key at https://github.com/settings/ssh/new
echo Then: ssh -T git@github.com
pause
