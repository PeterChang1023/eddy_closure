#!/bin/bash
# Run B and C after A finishes, 4 threads each (8 CPUs total), low priority.
cd /data92/PeterChang/eddy_closure/Code
while kill -0 1389163 2>/dev/null; do sleep 30; done
P=/home/PeterChang/miniconda3/envs/jupyter_git/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nohup taskset -c 0-3 nice -n 10 $P train_ddpm.py --epochs 200 --ema 0.999 --skill-every 20 --threads 4 --tag B_ema200 > ../logs/train_B_ema200.log 2>&1 &
sleep 2
nohup taskset -c 4-7 nice -n 10 $P train_ddpm.py --epochs 200 --ema 0.999 --skill-every 20 --threads 4 --hemi-flip --tag C_ema200_flip > ../logs/train_C_ema200_flip.log 2>&1 &
