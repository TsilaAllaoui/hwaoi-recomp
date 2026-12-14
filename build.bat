@echo off
setlocal DisableDelayedExpansion
if /i "%~1"=="--help" goto help
if not "%~3"=="" goto usage
set "nup=%~f1"
set "update=%~f2"
pushd "%~dp0" || exit /b 2
set "PYTHONUTF8=1"
if exist "work\build-tools.cmd" call "work\build-tools.cmd"
if not defined nup set "nup=%HWAOI_NUP%"
if not defined nup (
    popd
    goto usage
)
if not exist "%nup%" (
    echo NUP file not found: "%nup%"
    popd
    exit /b 2
)
if defined update if not exist "%update%" (
    echo Update NUP file not found: "%update%"
    popd
    exit /b 2
)
if not defined HWAOI_TOOLS set "HWAOI_TOOLS=F:\"
set "python_args="
if not defined HWAOI_PYTHON if exist ".venv\Scripts\python.exe" set "HWAOI_PYTHON=.venv\Scripts\python.exe"
if not defined HWAOI_PYTHON (
    where /q py.exe && (
        set "HWAOI_PYTHON=py.exe"
        set "python_args=-3"
    )
)
if not defined HWAOI_PYTHON set "HWAOI_PYTHON=python.exe"
if not defined HWAOI_TOOLCHAIN set "HWAOI_TOOLCHAIN=%HWAOI_TOOLS%\llvm-mingw"
if not defined HWAOI_DEPS set "HWAOI_DEPS=%HWAOI_TOOLS%\TotKDependencies\runtime\deps"
if not defined HWAOI_NINJA if exist "%HWAOI_TOOLS%\Ninja\ninja.exe" set "HWAOI_NINJA=%HWAOI_TOOLS%\Ninja\ninja.exe"
if not defined HWAOI_DOTNET if exist "%HWAOI_TOOLS%\DotNet\dotnet.exe" set "HWAOI_DOTNET=%HWAOI_TOOLS%\DotNet\dotnet.exe"
if not defined HWAOI_NINJA for /f "delims=" %%i in ('where ninja.exe 2^>nul') do if not defined HWAOI_NINJA set "HWAOI_NINJA=%%i"
if not defined HWAOI_DOTNET for /f "delims=" %%i in ('where dotnet.exe 2^>nul') do if not defined HWAOI_DOTNET set "HWAOI_DOTNET=%%i"
if not defined HWAOI_ZLIB if exist "%HWAOI_DEPS%\bin\zlib1.dll" set "HWAOI_ZLIB=%HWAOI_DEPS%\bin\zlib1.dll"
if not defined HWAOI_ZLIB set "HWAOI_ZLIB=%HWAOI_TOOLS%\GCC\ucrt64\bin\zlib1.dll"

set "output=work\build\hwaoi196608"
set "translator=%output%\xlate-managed-irbanks"
"%HWAOI_PYTHON%" %python_args% -c "import sys; print('Build Python:', sys.executable); sys.exit(sys.version_info < (3, 11))" || goto missing_python
"%HWAOI_PYTHON%" %python_args% -c "import lz4, numpy, zstandard" || goto missing_packages
if not exist "%HWAOI_TOOLCHAIN%\bin\clang.exe" goto missing_tools
if not exist "%HWAOI_DEPS%\lib\libzstd.a" goto missing_tools
if not exist "%HWAOI_NINJA%" goto missing_tools
if not exist "%HWAOI_ZLIB%" goto missing_tools
if exist "%translator%\totk_xlate.exe" if exist "%translator%\totk_xlate.id" goto compile_game
if not exist "%HWAOI_DOTNET%" goto missing_tools

:compile_game
set "pgo_args="
if defined HWAOI_PGO set pgo_args=--pgo "%HWAOI_PGO%"
set nup_args=--nup "%nup%"
if defined update set nup_args=%nup_args% --update-nup "%update%"
"%HWAOI_PYTHON%" %python_args% -u tools\hwaoi.py %nup_args% generate --display-settings --limit 0 --out work\generated\hwaoi196608-full || goto failed
"%HWAOI_PYTHON%" %python_args% -u tools\hwaoi.py %nup_args% build --toolchain "%HWAOI_TOOLCHAIN%" --deps "%HWAOI_DEPS%" --ninja "%HWAOI_NINJA%" %pgo_args% || goto failed
if not exist "%translator%\totk_xlate.exe" goto build_translator
if exist "%translator%\totk_xlate.id" goto finish
:build_translator
"%HWAOI_PYTHON%" %python_args% -u tools\build_xlate_hwaoi.py --dotnet "%HWAOI_DOTNET%" --out "%translator%" --online --no-vendor-reference || goto failed

:finish
copy /y "%HWAOI_ZLIB%" "%output%\zlib1.dll" >nul || goto failed
if exist "%HWAOI_TOOLS%\libdeflate\libdeflate.dll" (
    copy /y "%HWAOI_TOOLS%\libdeflate\libdeflate.dll" "%output%\libdeflate.dll" >nul || goto failed
    copy /y "%HWAOI_TOOLS%\libdeflate\COPYING.txt" "%output%\libdeflate-LICENSE.txt" >nul || goto failed
)
echo Built "%output%\hwaoi.exe"
echo Use warmup.bat to prebuild recorded shaders and play.bat to launch.
popd
exit /b 0

:missing_tools
echo Missing build tools. Check HWAOI_TOOLCHAIN, HWAOI_DEPS, HWAOI_NINJA, HWAOI_DOTNET and HWAOI_ZLIB.
popd
exit /b 2

:missing_python
echo Use Python 3.11 or newer. Create .venv or set HWAOI_PYTHON to its python.exe.
popd
exit /b 2

:missing_packages
echo Install the requirements into the build interpreter with
echo   "%HWAOI_PYTHON%" %python_args% -m pip install -r tools\requirements-hwaoi.txt
popd
exit /b 2

:failed
set "status=%errorlevel%"
echo Build failed with exit code %status%.
popd
exit /b %status%

:usage
echo Usage: %~nx0 "path\to\game.nup" ["path\to\update.nup"]
exit /b 2

:help
echo Usage: %~nx0 "path\to\game.nup" ["path\to\update.nup"]
exit /b 0
