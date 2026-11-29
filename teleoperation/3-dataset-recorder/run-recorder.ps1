$scriptRoot = $PSScriptRoot
$repoRoot = Split-Path $scriptRoot -Parent
$recorder = Join-Path $scriptRoot 'record_episode.py'

conda run -n hrl-recorder python $recorder @args
