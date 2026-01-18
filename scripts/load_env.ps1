param(
    [string]$EnvFile = ".env"
)

$resolved = Resolve-Path -Path $EnvFile -ErrorAction SilentlyContinue
if (-not $resolved) {
    Write-Error "환경 파일을 찾을 수 없습니다: $EnvFile"
    exit 1
}

Get-Content $resolved | ForEach-Object {
    if ($_ -match '^(?<key>[^#=\s][^=]*)=(?<val>.*)$') {
        $key = $matches['key'].Trim()
        $val = $matches['val']
        [System.Environment]::SetEnvironmentVariable($key, $val, 'Process')
    }
}

Write-Host "Loaded environment variables from $resolved"
