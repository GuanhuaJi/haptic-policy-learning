$appRoot = $PSScriptRoot
$srcDir = Join-Path $appRoot 'src'
$includeDir = Join-Path $appRoot 'include'
$buildDir = Join-Path $appRoot 'build'
$outputPath = Join-Path $appRoot 'read-telemetry.exe'

$staleProcesses = Get-Process 'read-telemetry' -ErrorAction SilentlyContinue
if ($staleProcesses) {
    $staleProcesses | Stop-Process -Force
}

if (-not (Test-Path $buildDir)) {
    New-Item -ItemType Directory -Path $buildDir | Out-Null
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

$sources = Get-ChildItem -Path $srcDir -Filter '*.c' -File | ForEach-Object { $_.FullName }
if (-not $sources) {
    throw "No source files found in $srcDir"
}

cl /nologo /TC /MD /DWIN32 /D_CONSOLE `
    /I"$includeDir" `
    /I"$env:OH_SDK_BASE\include" `
    /I"$env:OH_SDK_BASE\utilities\include" `
    "/Fo$buildDir\\" `
    @sources `
    /link `
    /LIBPATH:"$env:OH_SDK_BASE\lib\X64\Release" `
    /LIBPATH:"$env:OH_SDK_BASE\utilities\lib\X64\Release" `
    hd.lib hdu.lib `
    /OUT:"$outputPath"
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}

& $outputPath @args
exit $LASTEXITCODE
