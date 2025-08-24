@echo off
cd /d %~dp0
echo Installing dependencies...
pip install -r requirements.txt
echo Launching the Snake Game GUI...
python play_gui.py
pause
