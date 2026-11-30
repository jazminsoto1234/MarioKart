# Lanza (o reanuda) el entrenamiento del experto RL (simulador sin gráficos). Ctrl+C UNA vez = guarda y sale.
#   pwsh -File ppo_rl/run_expert.ps1 [-Run expert1] [-Actors 6] [-Teacher ppo_rl/teacher_params_v2.json]
param([string]$Run = "expert1", [int]$Actors = 6, [int]$Solo = 2, [string]$Teacher = "ppo_rl/teacher_params_v2.json",
      [string]$Until = "")
$Host.UI.RawUI.WindowTitle = "Experto RL $Run (Ctrl+C UNA vez para guardar y parar)"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUNBUFFERED = '1'; $env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force runs\night_logs | Out-Null
$a = @('-u', '-m', 'ppo_rl.expert', 'train', '--run', $Run, '--actors', $Actors, '--solo-actors', $Solo, '--teacher', $Teacher)
if ($Until) { $a += @('--until', $Until) }
& .venv\Scripts\python.exe @a 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch 'Antarctica|SDL sensor|Scripting engine' } |
    Tee-Object -FilePath "runs\night_logs\$Run.log" -Append
