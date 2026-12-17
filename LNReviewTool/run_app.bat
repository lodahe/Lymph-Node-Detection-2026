@echo off
REM Double-click to start the LN Review Tool (needs the "lndreview" conda env).
cd /d "%~dp0"
call conda activate lndreview
python run_app.py %*
if errorlevel 1 pause
