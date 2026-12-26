<#
.SYNOPSIS
URDT (Universal Robot Development & Training Platform) CLI wrapper for PowerShell (forwards to rl_v3.py).
Examples:
  .\rl_v3.ps1 status
  .\rl_v3.ps1 list
  .\rl_v3.ps1 smoke wheel_biped_pd
  .\rl_v3.ps1 run wheel_biped_pd --set algo.lr=2e-4 --tag baseline
  .\rl_v3.ps1 sweep wheel_biped_pd --axis algo.lr=1e-4,3e-4
  .\rl_v3.ps1 diff <runA> <runB>
  .\rl_v3.ps1 open panel
#>
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
python "$ScriptDir\rl_v3.py" @args
exit $LASTEXITCODE
