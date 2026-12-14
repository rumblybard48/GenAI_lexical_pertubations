# Export every slide to PNG using the local PowerPoint (for visual checking).
param([string]$Deck, [string]$Out)
New-Item -ItemType Directory -Force $Out | Out-Null
Get-ChildItem $Out -Filter *.png | Remove-Item -Force
$ppt = New-Object -ComObject PowerPoint.Application
$pres = $ppt.Presentations.Open($Deck, $true, $false, $false)
$pres.Export($Out, "PNG", 1600, 900)
$pres.Close()
$ppt.Quit()
Get-ChildItem $Out -Filter *.png | Select-Object -ExpandProperty FullName
