@echo off
setlocal DisableDelayedExpansion
set "game=%~dp0work\build\hwaoi196608\hwaoi.exe"
if not exist "%game%" (
    echo Run build.bat first.
    exit /b 2
)
if "%~1"=="" goto shaders
if /i not "%~1"=="--assets" goto usage
if not "%~2"=="" goto usage
set "HWAOI_ROMFS_VERIFY=full"
echo Checking NUP assets for future launches. This reads the package and saves a small verification record.
"%game%" --probe-romfs || exit /b 1

:shaders
"%game%" --warm-shaders
exit /b %errorlevel%

:usage
echo Usage: %~nx0 [--assets]
exit /b 2
