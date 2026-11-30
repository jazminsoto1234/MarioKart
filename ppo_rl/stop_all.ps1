# Para TODO lo del proyecto y deja la PC libre. Todo se reanuda después desde sus checkpoints.
#   pwsh -File ppo_rl/stop_all.ps1
# - DAgger y experto RL: se les manda Ctrl+C (guardan y salen); si en 60 s no salen, se cierran
#   (se pierde como mucho lo hecho desde el último checkpoint, ~2 min).
# - Afinados y evaluaciones del profesor (teacher_eval, official_eval): se cierran sin más; el
#   afinado ya guarda su mejor resultado en cada mejora.
Set-Location (Split-Path $PSScriptRoot -Parent)
$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
$train = $procs | Where-Object { $_.CommandLine -match 'ppo_rl\.(dagger|expert)|ppo_rl train' -and $_.CommandLine -match 'Python311' }
foreach ($p in $train) {
    Write-Host "Ctrl+C a $($p.ProcessId): $($p.CommandLine.Substring([Math]::Max(0, $p.CommandLine.Length - 70)))"
    & .venv\Scripts\python.exe ppo_rl\ctrlc.py $p.ProcessId
}
$deadline = (Get-Date).AddSeconds(60)
while ((Get-Date) -lt $deadline -and ($train | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue })) { Start-Sleep -Seconds 2 }
$all = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
$mine = @($all | Where-Object { $_.CommandLine -match 'ppo_rl|stk_agent' } | ForEach-Object { $_.ProcessId })
do {    # más sus procesos hijos (simuladores y actores), no otros Python del usuario
    $more = @($all | Where-Object { $mine -contains $_.ParentProcessId -and $mine -notcontains $_.ProcessId } | ForEach-Object { $_.ProcessId })
    $mine += $more
} while ($more.Count -gt 0)
$mine | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
Write-Host "Todo detenido. Para seguir: pwsh -File ppo_rl/run_dagger.ps1   (y, si se quiere, ppo_rl/run_expert.ps1)"
