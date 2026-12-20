@echo off
rem Start the 3-D world viewer WITHOUT OpenGL (the tkinter software renderer).
rem Usage: world_viewer_no_OGL.bat [WORLD.json] [options]
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 scripts\world_viewer.py --no-gl %*
) else (
    python scripts\world_viewer.py --no-gl %*
)
