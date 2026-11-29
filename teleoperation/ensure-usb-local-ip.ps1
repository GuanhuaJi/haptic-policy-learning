[CmdletBinding()]
param(
    [string]$AdapterDescriptionPattern = 'ASIX USB to Gigabit Ethernet',
    [string]$InterfaceAlias,
    [string]$IpAddress = '192.168.1.20',
    [ValidateRange(1, 32)]
    [int]$PrefixLength = 24,
    [ValidateRange(1, 3600)]
    [int]$PollSeconds = 2,
    [switch]$Watch,
    [switch]$RegisterTask,
    [string]$TaskName = 'EnsureUsbLocalIp'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Add-ArgumentIfPresent {
    param(
        [Parameter(Mandatory = $true)]
        [System.Collections.Generic.List[string]]$ArgumentList,

        [Parameter(Mandatory = $true)]
        [string]$Name,

        [AllowNull()]
        [object]$Value,

        [switch]$Switch
    )

    if ($Switch) {
        if ($Value) {
            $ArgumentList.Add($Name)
        }

        return
    }

    if ($null -ne $Value -and "$Value" -ne '') {
        $ArgumentList.Add($Name)
        $ArgumentList.Add("`"$Value`"")
    }
}

function Test-IsAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Start-ElevatedSelf {
    $powerShellPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $argumentList = New-Object 'System.Collections.Generic.List[string]'

    $argumentList.Add('-NoProfile')
    $argumentList.Add('-ExecutionPolicy')
    $argumentList.Add('Bypass')
    $argumentList.Add('-File')
    $argumentList.Add("`"$PSCommandPath`"")

    Add-ArgumentIfPresent -ArgumentList $argumentList -Name '-AdapterDescriptionPattern' -Value $AdapterDescriptionPattern
    Add-ArgumentIfPresent -ArgumentList $argumentList -Name '-InterfaceAlias' -Value $InterfaceAlias
    Add-ArgumentIfPresent -ArgumentList $argumentList -Name '-IpAddress' -Value $IpAddress
    Add-ArgumentIfPresent -ArgumentList $argumentList -Name '-PrefixLength' -Value $PrefixLength
    Add-ArgumentIfPresent -ArgumentList $argumentList -Name '-PollSeconds' -Value $PollSeconds
    Add-ArgumentIfPresent -ArgumentList $argumentList -Name '-Watch' -Value $Watch -Switch
    Add-ArgumentIfPresent -ArgumentList $argumentList -Name '-RegisterTask' -Value $RegisterTask -Switch
    Add-ArgumentIfPresent -ArgumentList $argumentList -Name '-TaskName' -Value $TaskName

    Start-Process -FilePath $powerShellPath -ArgumentList $argumentList -Verb RunAs | Out-Null
}

function Register-LocalUsbIpTask {
    $powerShellPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    if (-not (Test-Path $powerShellPath)) {
        throw "PowerShell executable not found: $powerShellPath"
    }

    $taskArguments = New-Object 'System.Collections.Generic.List[string]'
    $taskArguments.Add('-NoProfile')
    $taskArguments.Add('-ExecutionPolicy')
    $taskArguments.Add('Bypass')
    $taskArguments.Add('-WindowStyle')
    $taskArguments.Add('Hidden')
    $taskArguments.Add('-File')
    $taskArguments.Add("`"$PSCommandPath`"")
    $taskArguments.Add('-Watch')
    $taskArguments.Add('-AdapterDescriptionPattern')
    $taskArguments.Add("`"$AdapterDescriptionPattern`"")
    $taskArguments.Add('-IpAddress')
    $taskArguments.Add($IpAddress)
    $taskArguments.Add('-PrefixLength')
    $taskArguments.Add("$PrefixLength")
    $taskArguments.Add('-PollSeconds')
    $taskArguments.Add("$PollSeconds")

    if ($InterfaceAlias) {
        $taskArguments.Add('-InterfaceAlias')
        $taskArguments.Add("`"$InterfaceAlias`"")
    }

    $arguments = [string]::Join(' ', $taskArguments)

    $action = New-ScheduledTaskAction -Execute $powerShellPath -Argument $arguments
    $trigger = New-ScheduledTaskTrigger -AtLogOn
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew

    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -RunLevel Highest -Description 'Keep the ASIX USB Ethernet adapter fixed at 192.168.1.20/24 for the robot local network.' -Force | Out-Null

    Write-Host "Registered scheduled task '$TaskName'."
    Write-Host "It will start the USB IP watcher at logon with elevated privileges."
}

function Get-TargetAdapter {
    if ($InterfaceAlias) {
        return Get-NetAdapter -Name $InterfaceAlias -ErrorAction SilentlyContinue |
            Select-Object -First 1
    }

    return Get-NetAdapter -Physical -ErrorAction SilentlyContinue |
        Where-Object {
            $_.InterfaceDescription -like "*$AdapterDescriptionPattern*"
        } |
        Sort-Object Status, Name -Descending |
        Select-Object -First 1
}

function Get-Ipv4AddressesForInterface {
    param(
        [Parameter(Mandatory = $true)]
        [int]$InterfaceIndex
    )

    return Get-NetIPAddress -InterfaceIndex $InterfaceIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object {
            $_.IPAddress -ne '127.0.0.1'
        }
}

function Ensure-LocalUsbIp {
    $adapter = Get-TargetAdapter
    if (-not $adapter) {
        Write-Host "USB Ethernet adapter not found. Pattern: $AdapterDescriptionPattern"
        return $false
    }

    if ($adapter.Status -ne 'Up') {
        Write-Host "Adapter '$($adapter.Name)' is present but not connected (status: $($adapter.Status))."
        return $false
    }

    $currentIpv4 = @(Get-Ipv4AddressesForInterface -InterfaceIndex $adapter.ifIndex)
    $matchingAddress = $currentIpv4 | Where-Object {
        $_.IPAddress -eq $IpAddress -and $_.PrefixLength -eq $PrefixLength
    } | Select-Object -First 1

    if ($matchingAddress -and $currentIpv4.Count -eq 1) {
        Write-Host "Adapter '$($adapter.Name)' already uses $IpAddress/$PrefixLength."
        return $true
    }

    Write-Host "Configuring '$($adapter.Name)' ($($adapter.InterfaceDescription)) as $IpAddress/$PrefixLength"

    Set-NetIPInterface -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -Dhcp Disabled | Out-Null

    $defaultRoutes = Get-NetRoute -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue
    foreach ($route in $defaultRoutes) {
        Remove-NetRoute -InputObject $route -Confirm:$false -ErrorAction SilentlyContinue
    }

    foreach ($address in $currentIpv4) {
        Remove-NetIPAddress -InputObject $address -Confirm:$false -ErrorAction SilentlyContinue
    }

    New-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -IPAddress $IpAddress -PrefixLength $PrefixLength | Out-Null

    Write-Host "Applied static IPv4 $IpAddress/$PrefixLength to '$($adapter.Name)'."
    return $true
}

if (-not (Test-IsAdministrator)) {
    Write-Host 'Requesting Administrator privileges...'

    try {
        Start-ElevatedSelf
        return
    }
    catch {
        throw 'Administrator privileges are required to change adapter IP settings. Re-run the script and accept the UAC prompt.'
    }
}

if ($RegisterTask) {
    Register-LocalUsbIpTask
    return
}

Ensure-LocalUsbIp | Out-Null

if ($Watch) {
    Write-Host "Watching for USB Ethernet reconnects every $PollSeconds second(s). Press Ctrl+C to stop."
    while ($true) {
        try {
            Ensure-LocalUsbIp | Out-Null
        }
        catch {
            Write-Warning $_
        }

        Start-Sleep -Seconds $PollSeconds
    }
}