# Stock Recommender - Stop script
$ProjectDir = $PSScriptRoot

function Show-Balloon {
    param([string]$Title, [string]$Msg)
    try {
        Add-Type -AssemblyName System.Windows.Forms
        $ico         = New-Object System.Windows.Forms.NotifyIcon
        $ico.Icon    = [System.Drawing.SystemIcons]::Application
        $ico.Visible = $true
        $ico.ShowBalloonTip(3000, $Title, $Msg, [System.Windows.Forms.ToolTipIcon]::Info)
        Start-Sleep -Milliseconds 400
        $ico.Dispose()
    } catch {}
}

Set-Location $ProjectDir
docker compose stop 2>&1 | Out-Null

Show-Balloon "Stock System" "Services stopped. Docker Desktop still running."
