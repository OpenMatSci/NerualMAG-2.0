import multiprocessing as mp
import time
import os
import torch
from torch import nn
import torch.distributed as dist

from .UNet_nccl_mem import UNet
import torch.profiler as profiler
class UNetManager:
    def __init__(self, kc, inc, ouc, device_list, split, cpkt, input_shape):
        self.model_args = (kc, inc, ouc, device_list, split)

        self.cpkt = cpkt
        self.nproc = len(device_list)
        self.processes = []
        self.input_flag = torch.zeros(1, dtype=torch.int8, device='cpu').share_memory_()
        self.output_flag = torch.zeros(1, dtype=torch.int8, device='cpu').share_memory_()
        self.input_shm = torch.empty(input_shape, device=device_list[0])
        self.output_shm = torch.empty(input_shape, device=device_list[0])
        self.SLURM_node_rank   = int(os.environ["SLURM_NODEID"])     
        self.SLURM_world_size  = int(os.environ["SLURM_NNODES"])   

        self._start_workers()



    def _start_workers(self):
        for rank in range(self.nproc):
            if self.SLURM_world_size > 1:
                global_rank = rank + self.SLURM_node_rank * self.nproc
            else:
                global_rank = rank
            p = mp.Process(target=self._worker_fn, 
                           args=(global_rank, 
                                 self.model_args, 
                                 self.cpkt, 
                                 self.input_flag, 
                                 self.output_flag,
                                 self.input_shm if global_rank==0 else torch.empty_like(self.input_shm, device=self.model_args[3][rank]),
                                 self.output_shm if global_rank==0 else None))
            p.start()
            self.processes.append(p)

    @staticmethod
    def _worker_fn(rank, model_args, cpkt, input_flag, output_flag, input_shm, output_shm):
        model = UNet(*model_args).eval()
        model.load_weights(cpkt)
        split_y, split_x = model_args[4]

        model._setup(rank, split_y*split_x)
        model = torch.compile(model)

        with profiler.profile(
                activities=[
                    profiler.ProfilerActivity.CPU,
                    profiler.ProfilerActivity.CUDA,
                    ],
                on_trace_ready=profiler.tensorboard_trace_handler(f'./log_rank_{rank}'),
                record_shapes=True,
                profile_memory=True,
                with_stack=True
        ) as p:
            while True:
                while input_flag.item() == 0:
                    time.sleep(0.001)
                if input_flag == -1:
                    break
                dist.broadcast(input_shm, src=0)
                _, _, H, W = input_shm.shape
                i = rank // split_x
                j = rank % split_x
                split_H = H // split_y
                split_W = W // split_x
                local_input = input_shm[:, :, 
                                        i*split_H:(i+1)*split_H, 
                                        j*split_W:(j+1)*split_W].contiguous()
            
                output = model._unet_dist(rank, local_input)
                if rank == 0:
                    output_shm.copy_(output)
                    output_flag.fill_(1)
                p.step()
        model._cleanup()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    def predict(self, input_tensor: torch.Tensor):
        self.input_shm.copy_(input_tensor)
        self.input_flag.fill_(1)

        while self.output_flag == 0:
            time.sleep(0.001)
        self.output_flag.fill_(0)
        self.input_flag.fill_(0)
        return self.output_shm

    def close(self):
        self.input_flag.fill_(-1)
        for p in self.processes:
            p.join()
        torch.cuda.empty_cache()
