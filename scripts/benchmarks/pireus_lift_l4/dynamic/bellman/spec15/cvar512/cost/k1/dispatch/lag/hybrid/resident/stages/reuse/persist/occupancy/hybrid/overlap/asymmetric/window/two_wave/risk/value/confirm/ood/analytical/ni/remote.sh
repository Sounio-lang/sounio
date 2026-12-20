#!/bin/bash
exec slurm-live srun -p gpu-orangefs -w gpuorangefs-r770-proxmox -n1 -c1 --mem=256M -t 00:02:00 -D /tmp "$@"
