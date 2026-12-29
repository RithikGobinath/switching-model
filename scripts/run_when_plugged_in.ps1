# Runs scripts/full_baseline.sh in WSL, but only while the laptop is plugged in.
#
# On battery the GPU is throttled to about a third of its speed, so this pauses the run when the
# charger is unplugged and carries on when it's back. It keeps Windows awake only while running,
# without changing any power settings.
#
# Stop it early from Ubuntu:  touch ~/switching-model/results/logs/STOP
param(
    [string]$Distro = 'Ubuntu',
    [string]$Project = 'switching-model',   # folder inside your Ubuntu home
    [string]$Script = 'scripts/full_baseline.sh',
    [int]$MaxHours = 14,
    [int]$MaxStarts = 8                      # gives up if the run keeps crashing
)

$env:WSL_UTF8 = 1
Add-Type -AssemblyName System.Windows.Forms
Add-Type -Namespace SwitchingModel -Name Power -MemberDefinition `
    '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
$StayAwake = [uint32]2147483649   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$AllowSleep = [uint32]2147483648  # ES_CONTINUOUS

# Plain $variables in a command are lost on the way into WSL. $(...) works.
function Invoke-Ubuntu([string]$Command) {
    (wsl.exe -d $Distro -- bash -c $Command 2>$null | Out-String).Trim()
}
$Dir = (Invoke-Ubuntu 'echo $HOME') + "/$Project"
$Logs = "$Dir/results/logs"

function Write-Note([string]$Text) {
    $line = "[runner] $(Get-Date -Format 'MM-dd HH:mm:ss') $Text"
    Write-Host $line
    Invoke-Ubuntu "echo '$line' >> $Logs/runner.log" | Out-Null
}
function Test-Run {
    # The run is its own process group, so its helpers are counted and other programs never are
    (Invoke-Ubuntu "kill -0 -- -`$(cat $Logs/run.pid) && echo yes") -eq 'yes'
}
function Stop-Run {
    # Ctrl+C first, so the script can save its summary
    Invoke-Ubuntu "kill -INT -- -`$(cat $Logs/run.pid); sleep 10; kill -KILL -- -`$(cat $Logs/run.pid); true" | Out-Null
}

Invoke-Ubuntu "mkdir -p $Logs; rm -f $Logs/STOP $Logs/DONE" | Out-Null
Write-Note 'started'
$starts = 0
$last = ''
$until = (Get-Date).AddHours($MaxHours)

try {
    while ((Get-Date) -lt $until) {
        $plugged = [System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online'
        $now = if ($plugged) { 'plugged in' } else { 'on battery: waiting for the charger' }
        if ($now -ne $last) { Write-Note $now; $last = $now }

        $flags = Invoke-Ubuntu "ls $Logs | grep -E '^(STOP|DONE)$'"
        $running = Test-Run
        if ($flags -match 'STOP') { Stop-Run; Write-Note 'stopped by the STOP file'; break }
        if ($flags -match 'DONE' -and -not $running) { Write-Note 'finished'; break }

        if ($plugged) {
            [SwitchingModel.Power]::SetThreadExecutionState($StayAwake) | Out-Null
            if (-not $running) {
                if ($starts -ge $MaxStarts) { Write-Note "gave up after $MaxStarts starts, see full.log"; break }
                $starts++
                Write-Note "run started (start $starts)"
                Start-Process -WindowStyle Hidden -FilePath wsl.exe `
                    -ArgumentList '-d', $Distro, '--', 'setsid', '-w', 'bash', "$Dir/$Script"
            }
        }
        else {
            if ($running) { Stop-Run; Write-Note 'paused'; $starts-- }
            [SwitchingModel.Power]::SetThreadExecutionState($AllowSleep) | Out-Null
        }
        Start-Sleep 30
    }
}
finally {
    if (Test-Run) { Stop-Run }
    [SwitchingModel.Power]::SetThreadExecutionState($AllowSleep) | Out-Null
}
