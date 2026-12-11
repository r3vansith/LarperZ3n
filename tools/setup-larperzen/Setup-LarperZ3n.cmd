@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -STA -File "%~dp0Setup-LarperZ3n.ps1" %*
endlocal
