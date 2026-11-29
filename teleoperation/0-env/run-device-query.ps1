$versionOnly = $false
$forwardedArgs = @()
foreach ($arg in $args) {
    if ($arg -eq '-VersionOnly' -or $arg -eq '--version-only') {
        $versionOnly = $true
    }
    else {
        $forwardedArgs += $arg
    }
}

$workspaceRoot = Split-Path -Parent $PSScriptRoot
$sourcePath = Join-Path $PSScriptRoot 'query-device-capabilities.c'
$outputPath = Join-Path $PSScriptRoot 'query-device-capabilities.exe'

$staleProcesses = Get-Process 'query-device-capabilities' -ErrorAction SilentlyContinue
if ($staleProcesses) {
    $staleProcesses | Stop-Process -Force
}

$sdkBase = [Environment]::GetEnvironmentVariable('OH_SDK_BASE', 'Process')
if ([string]::IsNullOrWhiteSpace($sdkBase)) {
    $sdkBase = [Environment]::GetEnvironmentVariable('OH_SDK_BASE', 'Machine')
}
if ([string]::IsNullOrWhiteSpace($sdkBase)) {
    $sdkBase = 'C:\OpenHaptics\Developer\3.5.0'
}

if (-not (Test-Path $sdkBase)) {
    throw "OpenHaptics SDK path not found: $sdkBase"
}

$env:OH_SDK_BASE = $sdkBase

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) {
    throw 'vswhere.exe not found. Visual Studio Installer is required.'
}

$vsPath = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if ([string]::IsNullOrWhiteSpace($vsPath)) {
    throw 'No Visual Studio installation with the VC x86/x64 toolchain was found.'
}

$devShellDll = Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
Import-Module $devShellDll
Enter-VsDevShell -VsInstallPath $vsPath -DevCmdArguments '-arch=x64' | Out-Null

cl /nologo /TC /MD /DWIN32 /D_CONSOLE /I"$env:OH_SDK_BASE\include" "$sourcePath" /link /LIBPATH:"$env:OH_SDK_BASE\lib\X64\Release" hd.lib /OUT:"$outputPath"
if ($LASTEXITCODE -ne 0) {
    throw "Probe build failed with exit code $LASTEXITCODE"
}

if ($versionOnly) {
    & $outputPath --version-only @forwardedArgs
    exit $LASTEXITCODE
}

& $outputPath @forwardedArgs
exit $LASTEXITCODE