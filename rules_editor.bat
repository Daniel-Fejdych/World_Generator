@echo off
rem Start the rule-set editor. Usage: rules_editor.bat [RULES.json]
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 scripts\rules_editor.py %*
) else (
    python scripts\rules_editor.py %*
)
