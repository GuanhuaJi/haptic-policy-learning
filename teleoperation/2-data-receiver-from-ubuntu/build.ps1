$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Definition

$cmake = "C:\Program Files\CMake\bin\cmake.exe"
$mingw = "C:\pg\bin"

if (-not (Test-Path $cmake)) { Write-Error "CMake not found at $cmake"; exit 1 }
if (-not (Test-Path $mingw)) { Write-Error "MinGW not found at $mingw"; exit 1 }

$env:PATH = "$mingw;$env:PATH"

$build = Join-Path $here "build"
if (-not (Test-Path (Join-Path $build "CMakeCache.txt"))) {
    Write-Host "Configuring..."
    & $cmake -S $here -B $build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Building..."
& $cmake --build $build -j
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done: $(Join-Path $build 'udp_host_plot.exe')"
