@echo off
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Git is not installed. Download Git from https://git-scm.com/downloads first.
    pause
    exit /b 1
)

set /p REPO_URL=Paste your empty GitHub repo URL (e.g. https://github.com/user/med-imaging-harness-skill.git): 
if "%REPO_URL%"=="" (
    echo [ERROR] Repository URL cannot be empty.
    pause
    exit /b 1
)

if not exist ".git" git init
git add .
git commit -m "feat: publish med-imaging-harness skill"
git branch -M main
git remote remove origin >nul 2>nul
git remote add origin "%REPO_URL%"
git push -u origin main
if errorlevel 1 (
    echo [ERROR] git push failed. Check your GitHub login or repository URL.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] Skill repository pushed to GitHub!
pause
