<#
.SYNOPSIS
    Starts the EvidenceFlow AI local demo in one command on Windows.
    1. Creates .env from .env.example if missing (and replaces placeholder API_KEY).
    2. Starts Docker Compose backend services and waits for healthy /health.
    3. Runs the one-shot prewarm container to warm example queries.
    4. Starts the local Streamlit demo UI pointing at http://127.0.0.1:8000.
#>
param(
    [switch]$SkipStreamlit,
    [string]$ApiUrl = "http://127.0.0.1:8000"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

function Read-DotEnv {
    param([string]$Path)
    $map = @{}
    if (-not (Test-Path $Path)) { return $map }
    foreach ($line in Get-Content $Path) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#") -or -not $trimmed.Contains("=")) { continue }
        $parts = $trimmed.Split("=", 2)
        $map[$parts[0].Trim()] = $parts[1].Trim().Trim('"').Trim("'")
    }
    return $map
}

# 1. Ensure .env exists
$EnvPath = Join-Path $RepoRoot ".env"
if (-not (Test-Path $EnvPath)) {
    Write-Host "[1/4] Creating .env from .env.example..." -ForegroundColor Cyan
    Copy-Item (Join-Path $RepoRoot ".env.example") $EnvPath
    $content = Get-Content $EnvPath -Raw
    if ($content -match "API_KEY=your_api_key_here") {
        $randBytes = New-Object byte[] 24
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($randBytes)
        $genKey = ($randBytes | ForEach-Object { $_.ToString("x2") }) -join ""
        $content = $content -replace "API_KEY=your_api_key_here", "API_KEY=$genKey"
    }
    if ($content -match "GEMINI_API_KEY=your_gemini_api_key_here") {
        Write-Host "      No GEMINI_API_KEY configured yet; clearing placeholder so offline fallback works cleanly." -ForegroundColor Yellow
        $content = $content -replace "GEMINI_API_KEY=your_gemini_api_key_here", "GEMINI_API_KEY="
    }
    Set-Content -Path $EnvPath -Value $content -NoNewline
} else {
    Write-Host "[1/4] Using existing .env" -ForegroundColor Cyan
}

# 2. Check Docker & start backend services
Write-Host "[2/4] Starting Docker Compose services and waiting for healthy /health..." -ForegroundColor Cyan
docker info > $null 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Docker is not running. Start Docker Desktop and re-run .\scripts\run_demo_local.ps1"
}

docker compose up -d --build --wait --wait-timeout 300 postgres qdrant neo4j redis redis-security app
if ($LASTEXITCODE -ne 0) {
    throw "docker compose up failed with exit code $LASTEXITCODE"
}

$healthy = $false
for ($i = 1; $i -le 30; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "$ApiUrl/health" -TimeoutSec 5
        if ($resp.status -eq "ok") {
            $healthy = $true
            Write-Host "      API is healthy: $($resp | ConvertTo-Json -Compress)" -ForegroundColor Green
            break
        }
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $healthy) {
    throw "Timed out waiting for $ApiUrl/health to report status=ok."
}

# 3. Run one-shot prewarm
Write-Host "[3/4] Running one-shot cache prewarm..." -ForegroundColor Cyan
docker compose up --exit-code-from prewarm prewarm
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Prewarm exited with code $LASTEXITCODE; continuing to Streamlit."
}

if ($SkipStreamlit) {
    Write-Host "[4/4] -SkipStreamlit specified. Backend is ready at $ApiUrl" -ForegroundColor Green
    exit 0
}

# 4. Launch Streamlit locally
Write-Host "[4/4] Launching Streamlit demo at http://127.0.0.1:8501 ..." -ForegroundColor Cyan
$envMap = Read-DotEnv -Path $EnvPath
$env:EVIDENCEFLOW_API_URL = $ApiUrl
$env:API_KEY = $envMap["API_KEY"]
$env:DEMO_MODE = "true"

if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv sync --frozen
    uv run --frozen streamlit run src/evidenceflow/ui/streamlit_app.py --server.port 8501
} else {
    $venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) {
        & $venvPy -m streamlit run src/evidenceflow/ui/streamlit_app.py --server.port 8501
    } else {
        throw "Neither 'uv' nor '.venv\Scripts\python.exe' was found. Install uv or run 'uv sync --frozen'."
    }
}
