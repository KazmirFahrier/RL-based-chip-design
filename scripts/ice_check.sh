#!/bin/bash
# Run once on the cluster login node and send back the output:
#   bash scripts/ice_check.sh
# It only reads information; it starts no jobs and downloads nothing.
echo "== user / host";            whoami; hostname
echo "== slurm accounts and QOS"; sacctmgr -n show associations user=$USER format=Account%20,Partition%15,QOS%40 2>&1 | head -20
echo "== partitions (name, time limit, nodes, cpus, memory MB)"
sinfo -o "%15P %12l %6D %5c %8m" 2>&1 | head -20
echo "== QOS limits";             sacctmgr -n show qos format=Name%20,MaxWall%14,MaxTRESPU%40,MaxJobsPU%10,MaxSubmitPU%10 2>&1 | head -20
echo "== apptainer";              (command -v apptainer && apptainer --version) 2>&1 || (module avail apptainer 2>&1 | tail -5)
echo "== python";                 (command -v python3 && python3 -c 'import sys; print(sys.version.split()[0])'; python3 -c 'import numpy; print("numpy", numpy.__version__)') 2>&1
echo "== storage";                ls -ld ~/scratch 2>&1; df -h ~ ~/scratch 2>&1 | tail -3; (command -v pace-quota >/dev/null && pace-quota 2>&1 | head -20)
echo "== internet from login node"; (curl -sI -m 10 https://registry-1.docker.io/v2/ | head -1) 2>&1
