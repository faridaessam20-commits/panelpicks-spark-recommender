@echo off
cd /d "%~dp0"
echo Opening the dashboard in your browser... (close this window to stop it)
python -m streamlit run dashboard\app.py --server.headless false
pause
