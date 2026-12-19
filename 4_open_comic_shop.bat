@echo off
cd /d "%~dp0"
echo Opening Inky's Comic Shop in your browser...
python -m streamlit run shop\app.py --server.headless false
pause
