Write-Host "=== Test Start ===" -ForegroundColor Cyan

# Step 1: Check Docker
Write-Host "Checking Docker..." -ForegroundColor Yellow
try {
    $out = docker info 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Docker is running OK" -ForegroundColor Green
    } else {
        Write-Host "Docker not ready, exit code: $LASTEXITCODE" -ForegroundColor Red
    }
} catch {
    Write-Host "Docker error: $_" -ForegroundColor Red
}

# Step 2: Check project dir
$dir = "$PSScriptRoot"
if (-not (Test-Path $dir)) {
    $dir = Split-Path $MyInvocation.MyCommand.Path
    Write-Host "Using script dir: $dir" -ForegroundColor Yellow
}
Write-Host "Project dir: $dir" -ForegroundColor Cyan

# Step 3: Run docker compose
Write-Host "Running docker compose up -d ..." -ForegroundColor Yellow
Set-Location $dir
docker compose up -d
Write-Host "docker compose exit code: $LASTEXITCODE" -ForegroundColor Cyan

# Step 4: Open browser
Write-Host "Opening browser..." -ForegroundColor Yellow
Start-Process "http://localhost:8501/"

Write-Host "=== Done ===" -ForegroundColor Green
Read-Host "Press Enter to close"
