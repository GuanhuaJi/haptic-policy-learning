$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Definition
$exe  = Join-Path $here "build\udp_host_plot.exe"

if (-not (Test-Path $exe)) {
    Write-Error "Executable not found: $exe`nBuild it first: .\build.ps1"
    exit 1
}

Write-Host "Launching $exe"
& $exe
