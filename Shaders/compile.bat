@echo off
setlocal enabledelayedexpansion

set "OUTPUT_DIR=%~1"
if "%OUTPUT_DIR%"=="" set "OUTPUT_DIR=Compiled"
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

for %%f in (*.vert.hlsl *.frag.hlsl *.comp.hlsl) do (
    set "NAME=%%~nf"
    set "EXT=%%~xf"
    set "STAGE="
    echo %%f | findstr /I "\.vert\.hlsl" >nul && set "STAGE=vertex"
    echo %%f | findstr /I "\.frag\.hlsl" >nul && set "STAGE=fragment"
    echo %%f | findstr /I "\.comp\.hlsl" >nul && set "STAGE=compute"
    for %%t in (spv msl dxil) do (
        echo Compiling %%f -^> %OUTPUT_DIR%\!NAME!.%%t
        shadercross "%%f" -s HLSL -t !STAGE! -I Common -e main -o "%OUTPUT_DIR%\!NAME!.%%t" || exit /b 1
    )
    echo Reflecting %%f -^> %OUTPUT_DIR%\!NAME!.json
    shadercross "%%f" -s HLSL -d JSON -t !STAGE! -I Common -e main -o "%OUTPUT_DIR%\!NAME!.json" || exit /b 1
)
