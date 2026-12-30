# Starts or resumes Idea 1 in WSL, outside the Claude app, with no window.
$cmd = 'wsl.exe -e bash -lc "rm -f ~/objective_flows_runs/STOP; exec setsid --wait bash /mnt/c/Users/Kaustav/Desktop/ricciflow/objective_flows/experiments/objective_flows/run_all.sh >> ~/objective_flows_runs/driver.log 2>&1"'
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; ProcessStartupInformation = $si }
"started: code $($r.ReturnValue), process $($r.ProcessId)"
