@echo off
chcp 65001 >nul
cd /d "%~dp0"
python client.py %*
if errorlevel 1 pause
