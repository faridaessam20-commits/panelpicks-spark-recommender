@echo off
cd /d "%~dp0"
echo Installing Python packages (first time only)...
python -m pip install -r requirements.txt
echo.
echo Downloading the Goodreads comics data (about 475 MB)...
python scripts\download_data.py
echo.
echo Done. Now run 2_run_pipeline.bat
pause
