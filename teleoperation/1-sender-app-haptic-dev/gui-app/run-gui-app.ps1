$appRoot = $PSScriptRoot
$srcDir = Join-Path $appRoot 'src'
$includeDir = Join-Path $appRoot 'include'
$buildDir = Join-Path $appRoot 'build'
$outputPath = Join-Path $appRoot 'haptic-trajectory.exe'

$staleProcesses = Get-Process 'haptic-trajectory' -ErrorAction SilentlyContinue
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

$sources = Get-ChildItem -Path $srcDir -Filter '*.cpp' -File | ForEach-Object { $_.FullName }
if (-not $sources) {
    throw "No source files found in $srcDir"
}

cl /nologo /TP /MD /EHsc /std:c++17 /utf-8 /DWIN32 /D_CONSOLE /D_CRT_SECURE_NO_WARNINGS `
    /I"$includeDir" `
    /I"$env:OH_SDK_BASE\include" `
    /I"$env:OH_SDK_BASE\utilities\include" `
    "/Fo$buildDir\\" `
    @sources `
    /link `
    /LIBPATH:"$env:OH_SDK_BASE\lib\X64\Release" `
    /LIBPATH:"$env:OH_SDK_BASE\utilities\lib\X64\Release" `
    hd.lib hdu.lib glut32.lib opengl32.lib glu32.lib ws2_32.lib `
    /OUT:"$outputPath"
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}

$glutDll = Join-Path "$env:OH_SDK_BASE" 'utilities\lib\X64\Release\glut32.dll'
$glutDest = Join-Path $appRoot 'glut32.dll'
if ((Test-Path $glutDll) -and (-not (Test-Path $glutDest) -or ((Get-Item $glutDll).LastWriteTime -gt (Get-Item $glutDest).LastWriteTime))) {
    Copy-Item -Path $glutDll -Destination $glutDest -Force
}

# Resolve UDP destination + RX port (defaults must match Args.hpp).
$udpHost = '192.168.1.201'
$udpPort = 9000
$rxPort  = 9001
$rxDisabled = $false
for ($i = 0; $i -lt $args.Count; $i++) {
    if ($args[$i] -eq '--udp-host' -and ($i + 1) -lt $args.Count) {
        $udpHost = [string]$args[$i + 1]
    }
    elseif ($args[$i] -eq '--udp-port' -and ($i + 1) -lt $args.Count) {
        $udpPort = [string]$args[$i + 1]
    }
    elseif ($args[$i] -eq '--target-port' -and ($i + 1) -lt $args.Count) {
        $rxPort = [int]$args[$i + 1]
    }
    elseif ($args[$i] -eq '--no-target') {
        $rxDisabled = $true
    }
}

# Ensure inbound UDP RX port is allowed through Windows Firewall. The exe is
# rebuilt every run with a fresh path, so per-program rules don't stick --
# instead we keep a single named rule on the RX port. Idempotent: re-uses an
# existing rule, otherwise self-elevates once to create it.
if (-not $rxDisabled) {
    $ruleName = "Haptic GUI UDP RX $rxPort"
    $existingRule = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
    if (-not $existingRule) {
        $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
        if ($isAdmin) {
            New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol UDP -LocalPort $rxPort -Action Allow -Profile Any | Out-Null
            Write-Host ("Added firewall rule '{0}' (UDP {1} inbound)." -f $ruleName, $rxPort)
        }
        else {
            Write-Host ("Adding firewall rule '{0}' (UDP {1} inbound) -- elevation required..." -f $ruleName, $rxPort)
            $elevatedCmd = "New-NetFirewallRule -DisplayName '$ruleName' -Direction Inbound -Protocol UDP -LocalPort $rxPort -Action Allow -Profile Any | Out-Null"
            Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -ArgumentList @('-NoProfile', '-NonInteractive', '-Command', $elevatedCmd) | Out-Null
            $existingRule = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
            if (-not $existingRule) {
                Write-Warning "Firewall rule was not created. Inbound UDP $rxPort may be blocked; the GUI's UDP RX HUD will stay '(no packet yet)'."
            }
        }
    }
}

Write-Host ''
Write-Host '================================================================'
Write-Host (" UDP stream  ->  {0}:{1}" -f $udpHost, $udpPort)
Write-Host ' Payload     :   ASCII line, one packet per servo sample'
Write-Host '                 "t,x,y,z,roll,valid\n"'
Write-Host '                   t      seconds since GUI start'
Write-Host '                   x,y,z  mm, relative to captured origin'
Write-Host '                   roll   degrees, -180..180 (HD_CURRENT_GIMBAL_ANGLES[2])'
Write-Host '                   valid  1 while foot pedal (S key) is held, else 0'
Write-Host ''
Write-Host ' Prepare the Ubuntu receiver BEFORE launching:'
Write-Host ''
Write-Host (" 1. Open the UDP port in the firewall (one-time):")
Write-Host ("      sudo ufw allow {0}/udp" -f $udpPort)
Write-Host ''
Write-Host (" 2. Confirm no other process is bound to the port:")
Write-Host ("      sudo ss -lun | grep ':{0} '" -f $udpPort)
Write-Host ''
Write-Host (" 3. Start a listener. Quick smoke test (prints raw packets):")
Write-Host ("      nc -u -l -p {0}" -f $udpPort)
Write-Host '    Or with socat:'
Write-Host ("      socat -u UDP-RECV:{0} -" -f $udpPort)
Write-Host '    Or a minimal Python receiver (save as recv.py and run):'
Write-Host '      import socket'
Write-Host ("      s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)")
Write-Host ("      s.bind(('0.0.0.0', {0}))" -f $udpPort)
Write-Host '      while True:'
Write-Host '          data, addr = s.recvfrom(2048)'
Write-Host '          print(addr[0], data.decode().rstrip())'
Write-Host ''
Write-Host (" 4. From this Windows host you can sanity-check reachability with:")
Write-Host ("      Test-NetConnection {0} -Port {1} -InformationLevel Detailed" -f $udpHost, $udpPort)
Write-Host '    (UDP is connectionless; ping/route success != receiver bind ok.)'
Write-Host '================================================================'
Write-Host ''

& $outputPath @args
$appExitCode = $LASTEXITCODE

exit $appExitCode
