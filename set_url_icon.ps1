# Find a chart-like icon from Windows system DLLs and update the .url shortcut
$desktop = [Environment]::GetFolderPath('Desktop')
$urlFile = Join-Path $desktop "tai-stock.url"

# imageres.dll index 174 = line chart / trend icon on Win10/11
# shell32.dll  index 167 = bar chart icon
# Try imageres.dll 174 first
$iconDll   = "$env:SystemRoot\System32\imageres.dll"
$iconIndex = 174

$content = @"
[InternetShortcut]
URL=http://localhost:8501/
IconFile=$iconDll
IconIndex=$iconIndex
"@

Set-Content -Path $urlFile -Value $content -Encoding ASCII
Write-Host "Updated: $urlFile  (icon: imageres.dll,$iconIndex)"
