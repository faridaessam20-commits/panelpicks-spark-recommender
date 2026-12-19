@echo off
cd /d "%~dp0"
echo Running the full PanelPicks pipeline (about 1.5 hours)...
python run_pipeline.py all
echo.
echo Done. Now run 3_open_dashboard.bat
pause
