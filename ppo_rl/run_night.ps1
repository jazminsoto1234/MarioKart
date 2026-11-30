# Entrenamiento nocturno completo. Uso (desde cualquier carpeta):
#     powershell -ExecutionPolicy Bypass -File ppo_rl\run_night.ps1
#     (opcional) -Until 07:30   hora a la que PPO guarda y para, dejando tiempo a la evaluación
#
# Es idempotente: cada paso se salta o se reanuda si ya está hecho. Correrlo de nuevo la noche
# siguiente continúa el PPO desde runs/ppo_rl/main/last.pt.
#   1. Caché del Drive (salta episodios ya procesados)
#   2. Preentrenamiento AWR-BC + crítico (reanuda por época)
#   3. Evaluación oficial del BC en lighthouse (una vez)
#   4. PPO hasta -Until
#   5. Evaluación oficial del PPO (lighthouse + 2 pistas)
param([string]$Until = "07:30")

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONUTF8 = "1"
$py = Join-Path $root ".venv\Scripts\python.exe"
$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
New-Item -ItemType Directory -Force "runs\night_logs" | Out-Null
$log = "runs\night_logs\night_$stamp.log"

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Say($text) { $text | Tee-Object -FilePath $log -Append | Out-Host }

function Step($name, [scriptblock]$cmd) {
    $t = Get-Date
    Say "`n===== $name ($(Get-Date -Format 'HH:mm')) ====="
    & $cmd 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch "Antarctica|SDL sensor" } |
        Tee-Object -FilePath $log -Append | Out-Host
    $code = $LASTEXITCODE
    Say "----- $name terminó con código $code en $([int]((Get-Date) - $t).TotalMinutes) min"
    return $code
}

Say "Log: $log  | PPO hasta las $Until"

# Si ya hay otra construcción de la caché corriendo (p. ej. lanzada a mano), esperar a que acabe
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
       Where-Object { $_.CommandLine -match "build-dataset" }) {
    Say "Hay otra construcción de la caché en curso; espero 1 min ($(Get-Date -Format 'HH:mm'))..."
    Start-Sleep 60
}

# 1. Caché (≈30 min la primera vez; segundos si ya está)
$c = Step "1/5 Cache" { & $py -m ppo_rl build-dataset --config ppo_rl/configs/pretrain.yaml }
if ($c -ne 0) { Say "ERROR en la cache: revisar ppo_rl/cache/cache_errors.txt y el log."; exit 1 }

# 2. Preentrenamiento (≈1,5–2 h la primera vez)
$c = Step "2/5 Pretrain BC" { & $py -m ppo_rl pretrain --config ppo_rl/configs/pretrain.yaml --until $Until }
if (-not (Select-String -Path $log -Pattern "\[pretrain\] Terminado" -Quiet)) {
    Say "Preentrenamiento sin terminar (se reanuda al volver a correr el script). No arranco PPO."
    exit 1
}

# 3. Evaluación oficial del BC (una carrera completa, 3 vueltas, lighthouse, slot 0; se salta si ya está)
Step "3/5 Eval BC (harness oficial)" { & $py -m ppo_rl.official_eval ppo_rl/agent_bc.json --tracks lighthouse --slots 0 --out runs/official_eval/bc } | Out-Null

# 4. PPO hasta la hora indicada
$c = Step "4/5 PPO" { & $py -m ppo_rl train --config ppo_rl/configs/main.yaml --until $Until }

# 5. Evaluación oficial del PPO de esta noche
if (Test-Path "runs\ppo_rl\main\policy.pt") {
    Step "5/5 Eval PPO (harness oficial)" { & $py -m ppo_rl.official_eval ppo_rl/agent.json --tracks lighthouse zengarden black_forest --slots 0 --out "runs/official_eval/main_$stamp" } | Out-Null
}
Say "`nListo. Resumen: runs/official_eval/*/summary.json | Métricas: tensorboard --logdir runs/ppo_rl"
