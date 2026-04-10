# Run this once to create the desktop shortcut
$ps1Path  = Join-Path $PSScriptRoot "start_stock.ps1"
$desktop  = [Environment]::GetFolderPath('Desktop')
$lnkPath  = Join-Path $desktop "StockSystem.lnk"
$dockerExe = Join-Path $env:ProgramFiles "Docker\Docker\Docker Desktop.exe"

$shell    = New-Object -ComObject WScript.Shell
$sc       = $shell.CreateShortcut($lnkPath)
$sc.TargetPath       = "powershell.exe"
$sc.Arguments        = "-WindowStyle Hidden -ExecutionPolicy Bypass -File `"$ps1Path`""
$sc.WorkingDirectory = $PSScriptRoot
$sc.Description      = "Start Stock Recommender System"
$sc.WindowStyle      = 7

if (Test-Path $dockerExe) {
    $sc.IconLocation = "$dockerExe,0"
}

$sc.Save()
Write-Host "Shortcut created: $lnkPath"
