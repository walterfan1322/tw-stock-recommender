# Stock Recommender - One-click launcher
# Uses $PSScriptRoot so it works regardless of where the script lives

$ProjectDir = $PSScriptRoot

function Test-PortAvailable {
    param([int]$Port)

    try {
        $null = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop
        return $false
    } catch {
        return $true
    }
}

function Get-FreePort {
    param(
        [int]$StartPort = 8501,
        [int]$MaxAttempts = 20
    )

    for ($offset = 0; $offset -lt $MaxAttempts; $offset++) {
        $port = $StartPort + $offset
        if (Test-PortAvailable -Port $port) {
            return $port
        }
    }

    throw "No free port found starting at $StartPort"
}

function Get-RunningStreamlitPort {
    param([string]$ProjectDir)

    try {
        $portInfo = docker compose --project-directory $ProjectDir port streamlit 8501 2>$null
        if ($LASTEXITCODE -eq 0 -and $portInfo) {
            $hostPort = ($portInfo.Trim() -split ":")[-1]
            if ($hostPort -match '^\d+$') {
                return [int]$hostPort
            }
        }
    } catch {}

    return $null
}

function Wait-HttpReady {
    param(
        [string]$Url,
        [int]$TimeoutSeconds = 60
    )

    $waited = 0
    while ($waited -lt $TimeoutSeconds) {
        try {
            $r = Invoke-WebRequest -Uri $Url -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
            if ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500) {
                return $true
            }
        } catch {}

        Start-Sleep -Seconds 2
        $waited += 2
    }

    return $false
}

# Balloon notification helper
function Show-Balloon {
    param([string]$Title, [string]$Msg)
    try {
        Add-Type -AssemblyName System.Windows.Forms
        $ico          = New-Object System.Windows.Forms.NotifyIcon
        $ico.Icon     = [System.Drawing.SystemIcons]::Application
        $ico.Visible  = $true
        $ico.ShowBalloonTip(4000, $Title, $Msg, [System.Windows.Forms.ToolTipIcon]::Info)
        Start-Sleep -Milliseconds 400
        $ico.Dispose()
    } catch {}
}

# 1. Check if Docker daemon is ready
$dockerReady = $false
try {
    $null = docker info 2>&1
    if ($LASTEXITCODE -eq 0) { $dockerReady = $true }
} catch {}

if (-not $dockerReady) {
    Show-Balloon "Stock System" "Starting Docker Desktop, please wait..."

    $exe = Join-Path $env:ProgramFiles "Docker\Docker\Docker Desktop.exe"
    if (Test-Path $exe) {
        Start-Process $exe
    } else {
        Start-Process "Docker Desktop"
    }

    # Wait up to 90 seconds for Docker
    $waited = 0
    while ($waited -lt 90) {
        Start-Sleep -Seconds 4
        $waited += 4
        try {
            $null = docker info 2>&1
            if ($LASTEXITCODE -eq 0) { $dockerReady = $true; break }
        } catch {}
    }

    if (-not $dockerReady) {
        Show-Balloon "Stock System" "ERROR: Docker timed out. Please start Docker Desktop manually."
        exit 1
    }
}

# 2. Resolve Streamlit port
$streamlitPort = Get-RunningStreamlitPort -ProjectDir $ProjectDir
if (-not $streamlitPort) {
    $streamlitPort = Get-FreePort -StartPort 8501
}

$env:STREAMLIT_HOST_PORT = "$streamlitPort"
$AppUrl = "http://localhost:$streamlitPort/"

if ($streamlitPort -ne 8501) {
    Show-Balloon "Stock System" "Port 8501 is busy. Using http://localhost:$streamlitPort/"
}

# 3. Start containers
Show-Balloon "Stock System" "Starting services (including Dagster)..."
Set-Location $ProjectDir
$null = docker compose up -d --build postgres redis dagster api streamlit 2>&1
if ($LASTEXITCODE -ne 0) {
    Show-Balloon "Stock System" "ERROR: Failed to start required services."
    exit 1
}

# 4. Ensure database schema exists before the app tries to update/query data
if (-not (Wait-HttpReady -Url "http://localhost:8000/health" -TimeoutSeconds 60)) {
    Show-Balloon "Stock System" "ERROR: API did not become ready in time."
    exit 1
}

$null = docker compose exec -T api alembic upgrade head 2>&1
if ($LASTEXITCODE -ne 0) {
    Show-Balloon "Stock System" "ERROR: Database migration failed."
    exit 1
}

# 5. Wait for Streamlit to respond
$ready  = $false
$waited = 0
while ($waited -lt 40) {
    Start-Sleep -Seconds 2
    $waited += 2
    try {
        $r = Invoke-WebRequest -Uri $AppUrl -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch {}
}

# 6. Open browser
Start-Process $AppUrl

if ($ready) {
    Show-Balloon "Stock System Ready!" "Browser opened - enjoy!"
} else {
    Show-Balloon "Stock System" "Services starting... refresh if page not ready."
}
