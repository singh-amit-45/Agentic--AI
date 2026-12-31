@echo off
if "%~1"=="" (echo Please give a commit message & exit /b 1)
git add . && git commit -m "%~1" && git push