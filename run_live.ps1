param(
    [string]$Config = ".\config.yaml",
    [int]$IntervalMinutes = 15,
    [switch]$GeminiReview
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$pythonExe = Join-Path -Path $scriptDir -ChildPath ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    $pythonExe = "python"
}

if ($IntervalMinutes -lt 1) {
    throw "IntervalMinutes must be >= 1."
}

Write-Host "[run_live] starting loop with interval $IntervalMinutes minute(s)."
while ($true) {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[run_live] $timestamp → launching run_backtest"
    $args = @("-m", "src.run_backtest", "--config", $Config)
    if ($GeminiReview -or $true) {
        $args += @("--gemini_review", "true")
    }
    & $pythonExe @args
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "run_backtest exited with code $LASTEXITCODE"
    }
    Start-Sleep -Seconds ($IntervalMinutes * 60)
}
