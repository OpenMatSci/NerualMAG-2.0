# -*- coding: utf-8 -*-

import numpy as np
import time
import argparse
import torch
import os
import multiprocessing as mp
import torch.distributed as dist
import subprocess
import torch.profiler as profiler
from libs.misc import Culist, spin_prepare
import libs.MAG2305_fft_pal as MAG2305


def initialize_models(args, devicelist):
    #Initialize MAG2305 models.
    film1 = MAG2305.mmModel(types='bulk', size=(args.w, args.w, args.layers), cell=(3,3,3), 
                            Ms=args.Ms, Ax=args.Ax, Ku=args.Ku, Kvec=args.Kvec, 
                            devicelist=devicelist, distributedFFT = True
                            )
    print('Creating {} layer models \n'.format(args.layers))

    # spin initialization cases
    spin_split = np.random.randint(low=2, high=32)
    rand_seed = np.random.randint(low=0, high=100000)
    spin = spin_prepare(spin_split, film1, rand_seed)
    film1.SpinInit(spin)

    # Initialize demag matrix
    time_start = time.time()
    film1.DemagInit(path = f"./FDMW_{args.w}.pt")
    time_finish = time.time()
    print('Time cost: {:f} s for getting demag matrix \n'.format(time_finish-time_start))

    return film1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Unet speed test')
    parser.add_argument('--gpu', type=int, nargs='+', default=[0], help='GPU IDs, e.g. --gpu 0 1 2')
    parser.add_argument('--krn',        type=int,   default=16,        help='unet first layer kernels (default: 16)')
    parser.add_argument('--profile',    type=str,   default='False',   help='unet with profiler (default: False)')

    parser.add_argument('--w',          type=int,    default=32,        help='MAG model size (default: 32)')
    parser.add_argument('--layers',     type=int,    default=2,         help='MAG model layers (default: 2)')

    parser.add_argument('--Ms',         type=float,  default=1000,      help='MAG model Ms (default: 1000)')
    parser.add_argument('--Ax',         type=float,  default=0.5e-6,    help='MAG model Ax (default: 0.5e-6)')
    parser.add_argument('--Ku',         type=float,  default=0.0,       help='MAG model Ku (default: 0.0)')
    parser.add_argument('--Kvec',       type=Culist, default=(0,0,1),   help='MAG model Kvec (default: (0,0,1))')
    parser.add_argument('--damping',    type=float,  default=0.1,       help='MAG model damping (default: 0.1)')
    parser.add_argument('--Hext_val',   type=float,  default=0,         help='external field value (default: 0.0)')
    parser.add_argument('--Hext_vec',   type=Culist, default=(1,0,0),   help='external field vector (default:(1,0,0))')

    parser.add_argument('--dtime',      type=float,  default=1.0e-13,   help='real time step (default: 1.0e-13)')
    parser.add_argument('--n_loop',     type=int,    default=100,       help='loop number (default: 100)')
    args = parser.parse_args()
    
    device_list = [f'cuda:{i}' for i in args.gpu]
    
    hostnames = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_NODELIST"]])\
                        .decode().split()
    master_addr = hostnames[0]
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = "12355"

    rank = int(os.environ["SLURM_PROCID"])
    local_rank = int(os.environ["SLURM_LOCALID"]) 
    local_world_size = int(os.environ["SLURM_NTASKS"])

    SLURM_node_rank   = int(os.environ["SLURM_NODEID"])     
    SLURM_world_size  = int(os.environ["SLURM_NNODES"])     
    worldsize = local_world_size * SLURM_world_size

    dist.init_process_group(backend='nccl', rank=rank, world_size=worldsize)

    
    film1 = initialize_models(args, device_list)

    ######################
    # MAG2305 speed test #
    ######################
    #MAG2305 spin calc speed test
    spin_step_times = torch.zeros(args.n_loop)
    if args.profile == 'True':
        with profiler.profile(
            activities=[
                profiler.ProfilerActivity.CPU,
                profiler.ProfilerActivity.CUDA,
            ],
            on_trace_ready=profiler.tensorboard_trace_handler(f'./log_spin_fft_{args.w}'),
            record_shapes=True,
            profile_memory=True,
            with_stack=True
        ) as p:
            for i in range(args.n_loop):
                if i==10:
                    for d in args.gpu:
                        torch.cuda.synchronize(d)
                    start_time = time.time()
                error_mm = film1.SpinLLG_RK4()
                p.step()

            for d in args.gpu:
                torch.cuda.synchronize(d)
            end_time = time.time()
        Spin_speed = torch.mean(spin_step_times[10:]).item()

    else:
        for i in range(args.n_loop):
            if i==10:
                for d in args.gpu:
                    torch.cuda.synchronize(d)
                start_time = time.time()
            error_mm = film1.SpinLLG_RK4()
        for d in args.gpu:
            torch.cuda.synchronize(d)
        end_time = time.time()

    Spin_speed = (end_time - start_time) / (args.n_loop-10)

    # FFT Hd calculation speed test
    hd_calc_times = torch.zeros(args.n_loop)
    if args.profile == 'True':
        with profiler.profile(
            activities=[
                profiler.ProfilerActivity.CPU,
                profiler.ProfilerActivity.CUDA,
            ],
            on_trace_ready=profiler.tensorboard_trace_handler(f'./log_hd_fft_{args.w}'),
            record_shapes=True,
            profile_memory=True,
            with_stack=True
        ) as p:
            for i in range(args.n_loop):
                if i==10:
                    for d in args.gpu:
                        torch.cuda.synchronize(d)
                    start_time = time.time()
                film1.Demag()
                p.step()

            for d in args.gpu:
                torch.cuda.synchronize(d)
            end_time = time.time()
    else:
        for i in range(args.n_loop):
            if i==10:
                for d in args.gpu:
                    torch.cuda.synchronize(d)
                start_time = time.time()

            film1.Demag()
        for d in args.gpu:
            torch.cuda.synchronize(d)
        end_time = time.time()
    Hd_speed = (end_time - start_time) / (args.n_loop-10) * 4
    
    print(f'||MAG_size: {args.w} || Spin calc speed: {Spin_speed:.1e} s || Hd calc speed: {Hd_speed:.1e} s||')

