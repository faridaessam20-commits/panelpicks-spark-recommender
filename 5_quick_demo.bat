@echo off
cd /d "%~dp0"
echo Running a small live demo (10%% of the readers, results in results_demo)...
python run_pipeline.py demo
echo.
echo Done. Opening the dashboard with the demo results...
set PP_RESULTS_DIR=%~dp0results_demo
python -m streamlit run dashboard\app.py --server.headless false
pause
