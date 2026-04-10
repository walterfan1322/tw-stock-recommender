# Clear Windows icon cache so the new shortcut icon shows up
Stop-Process -Name explorer -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 1

$cacheFiles = @(
    "$env:LOCALAPPDATA\IconCache.db",
    "$env:LOCALAPPDATA\Microsoft\Windows\Explorer\iconcache*.db",
    "$env:LOCALAPPDATA\Microsoft\Windows\Explorer\thumbcache*.db"
)
foreach ($f in $cacheFiles) {
    Get-Item $f -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}

Start-Process explorer
Write-Host "Icon cache cleared. Explorer restarted."
