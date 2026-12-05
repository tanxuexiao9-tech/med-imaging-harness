@echo off
chcp 65001 >nul
cd /d "%~dp0"

where git >nul 2>nul
if errorlevel 1 (
    echo [ERROR] 未检测到 Git，请先安装 Git: https://git-scm.com/downloads
    pause
    exit /b 1
)

set "DEFAULT_URL=https://github.com/tanxuexiao9-tech/med-imaging-harness.git"
set "REPO_URL="
set /p REPO_URL=直接按回车同步到默认仓库 (%DEFAULT_URL%)，或粘贴其他仓库地址: 
if "%REPO_URL%"=="" set "REPO_URL=%DEFAULT_URL%"

if not exist ".git" git init

for /f "delims=" %%i in ('git config user.name 2^>nul') do set "GIT_NAME=%%i"
for /f "delims=" %%i in ('git config user.email 2^>nul') do set "GIT_EMAIL=%%i"
if "%GIT_NAME%"=="" git config user.name "tanxuexiao9-tech"
if "%GIT_EMAIL%"=="" git config user.email "tanxuexiao9-tech@users.noreply.github.com"

git add -A
git diff --cached --quiet
if errorlevel 1 (
    git commit -m "chore: full sync latest med-imaging-harness"
) else (
    echo [INFO] 当前没有新的改动，将直接推送最新提交...
)

git branch -M main
git remote remove origin >nul 2>nul
git remote add origin "%REPO_URL%"

echo [INFO] 正在强制覆盖更新到 %REPO_URL% (main 分支)...
git push -u origin main --force
if errorlevel 1 (
    echo.
    echo [ERROR] 推送失败，请检查 GitHub 登录状态或代理网络。
    pause
    exit /b 1
)

echo.
echo [SUCCESS] 已将当前目录全部最新代码强制同步到 GitHub！
pause