# Checks every 5 minutes; if the sweep is not running and runs are missing, starts it again (finished runs are kept).
$d = 'C:\Users\Kaustav\Desktop\ricciflow\ricci_pointcloud'; $n = 0
while ($n -lt 20) {
  if (@(Get-ChildItem "$d\results\final\*.json" -ErrorAction SilentlyContinue).Count -ge 36) { break }
  wsl -e pgrep -f ricci_pointcloud/sweep.sh | Out-Null
  if ($LASTEXITCODE -eq 1) {
    $n++; "$(Get-Date -Format 's') restart $n" | Out-File "$d\results\watch.log" -Append -Encoding utf8
    Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$d\launch.ps1"
  }
  Start-Sleep 300
}
"$(Get-Date -Format 's') watcher ended after $n restarts" | Out-File "$d\results\watch.log" -Append -Encoding utf8
