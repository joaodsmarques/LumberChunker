@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -m lumberchunker serve --open %*
) else (
    python -m lumberchunker serve --open %*
)
if errorlevel 1 pause
