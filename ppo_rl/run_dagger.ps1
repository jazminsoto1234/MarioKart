# Lanza (o reanuda) el DAgger en esta ventana. Ctrl+C UNA vez = guarda y sale.
#   pwsh -File ppo_rl/run_dagger.ps1 [-Run dagger2] [-Expert runs/ppo_rl/expert1/expert.npz] [-Teacher ppo_rl/teacher_params.json]
param([string]$Run = "dagger2", [string]$Expert = "", [string]$Teacher = "ppo_rl/teacher_params.json",
      [int]$Buffer = 50000, [string]$Init = "runs/ppo_rl/dagger/policy_final_20261116.pt", [string]$Until = "",
      [int]$Envs = 0,   # 2 = modo ligero (mitad de RAM y CPU) para cuando se está usando la PC
      [double]$Lr = 0,      # 0 = el de dagger.py (3e-4)
      [double]$Adapt = 0,   # p. ej. 4: hasta 4× más carreras en las pistas donde el alumno va peor
      [switch]$Disk)    # -Disk: frames del buffer en disco (para -Buffer de cientos de miles, varias pistas)
$Host.UI.RawUI.WindowTitle = "DAgger $Run (Ctrl+C UNA vez para guardar y parar)"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUNBUFFERED = '1'; $env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force runs\night_logs | Out-Null
$a = @('-u', '-m', 'ppo_rl.dagger', '--config', "ppo_rl/configs/$Run.yaml", '--buffer', $Buffer, '--min-free-gb', '0.6',
       '--init', $Init, '--teacher', $Teacher)
if ($Expert) { $a += @('--expert', $Expert) }
if ($Disk) { $a += @('--disk-buffer') }
if ($Adapt -gt 0) { $a += @('--adapt-tracks', $Adapt) }
if ($Lr -gt 0) { $a += @('--lr', $Lr) }
if ($Envs -gt 0) { $a += @('--envs', $Envs) }
if ($Until) { $a += @('--until', $Until) }
& .venv\Scripts\python.exe @a 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch 'Antarctica|SDL sensor' } |
    Tee-Object -FilePath "runs\night_logs\$Run.log" -Append
