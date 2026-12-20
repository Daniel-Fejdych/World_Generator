@echo off
rem Start the 3-D world viewer. Usage: world_viewer.bat [WORLD.json] [options]
rem Without a file the viewer opens its main menu. Uses the OpenGL viewer
rem (pyglet + numpy, see requirements-viewer.txt) and falls back to the Tk
rem viewer automatically when they are missing.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 scripts\world_viewer.py %*
) else (
    python scripts\world_viewer.py %*
)
