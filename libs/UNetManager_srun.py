import multiprocessing as mp
import time

import torch
from torch import nn
import torch.distributed as dist

from .UNet_nccl_srun_ohalo import UNet
import torch.profiler as profiler
class UNetManager:
    def __init__(self, rank, kc, inc, ouc, device, split, cpkt, input_shape):
        model_args = (kc, inc, ouc, device, split)

        self.rank = rank
        self.device = torch.device(device)
        model = UNet(rank,*model_args).eval().to(self.device)
        model.load_weights(cpkt)
        self.model = torch.compile(model)
        self.input_shape = tuple(input_shape)
        self.split = split
    def predict(self, input_tensor: torch.Tensor):
        # if self.rank != 0:
        #     input_tensor = torch.empty(self.input_shape, dtype=torch.float32, device=self.device)
        # dist.broadcast(input_tensor, src=0)
        _, _, H, W = input_tensor.shape
        split_y, split_x = self.split
        i = self.rank // split_x
        j = self.rank % split_x
        split_H = H // split_y
        split_W = W // split_x
        local_input = input_tensor[:, :, 
                                i*split_H:(i+1)*split_H, 
                                j*split_W:(j+1)*split_W].contiguous()
    
        output = self.model._unet_dist(local_input)
        return output

