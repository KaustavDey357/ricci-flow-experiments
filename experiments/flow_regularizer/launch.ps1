# Starts or resumes stage 1. Finished runs are skipped. Keeps Windows awake only while this runs.
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','<this file>'
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null
wsl.exe -e bash -c "cd /mnt/c/Users/Kaustav/Desktop/ricciflow/flow_regularizer/experiments/flow_regularizer && mkdir -p results && export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 && R=~/projects/Ricci-Flow_Feature-Geometry && exec flock -n ~/.idea8a_sweep.lock nice -n 10 `$R/.venv/bin/python sweep.py `$R/data confirm >> results/sweep.log 2>&1"
