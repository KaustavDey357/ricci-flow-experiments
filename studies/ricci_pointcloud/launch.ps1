# Runs the sweep in WSL and keeps the laptop awake only while it runs.
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
wsl -e bash -c "/mnt/c/Users/Kaustav/Desktop/ricciflow/ricci_pointcloud/sweep.sh >> /mnt/c/Users/Kaustav/Desktop/ricciflow/ricci_pointcloud/results/sweep.log 2>&1"
