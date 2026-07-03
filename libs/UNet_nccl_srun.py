import torch
import os
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from typing import Optional, Dict, List
import copy
import torch.profiler as profiler

DIRECTIONS = {
    "up":        (-1,  0),
    "down":      ( 1,  0),
    "left":      ( 0, -1),
    "right":     ( 0,  1),
    "upleft":    (-1, -1),
    "upright":   (-1,  1),
    "downleft":  ( 1, -1),
    "downright": ( 1,  1),
}

OPPOSITE = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
    "upleft": "downright",
    "upright": "downleft",
    "downleft": "upright",
    "downright": "upleft",
}

HALO_PLACEMENT = {
    "up":        lambda hs, H, W: (slice(0, 1),        slice(hs, W-hs)),
    "down":      lambda hs, H, W: (slice(H-1, H),      slice(hs, W-hs)),
    "left":      lambda hs, H, W: (slice(hs, H-hs),     slice(0, 1)),
    "right":     lambda hs, H, W: (slice(hs, H-hs),     slice(W-1, W)),
    "upleft":    lambda hs, H, W: (slice(0, 1),        slice(0, 1)),
    "upright":   lambda hs, H, W: (slice(0, 1),        slice(W-1, W)),
    "downleft":  lambda hs, H, W: (slice(H-1, H),      slice(0, 1)),
    "downright": lambda hs, H, W: (slice(H-1, H),      slice(W-1, W)),
}

def initialize_model_with_pretrained_weights(new_model, pretrained_model_path):
    pretrained_weights = torch.load(pretrained_model_path)
    
    new_model_state_dict = new_model.state_dict()
    
    for name, param in new_model_state_dict.items():
        # print(name)
        if name in pretrained_weights:
            new_model_state_dict[name].copy_(pretrained_weights[name])
            continue
        if name == 'weight_s0':
            new_model_state_dict[name].copy_(pretrained_weights['s0.weight'])
        if name == 'bias_s0':
            new_model_state_dict[name].copy_(pretrained_weights['s0.bias'])
        if name == 'weight_up0':
            new_model_state_dict[name].copy_(pretrained_weights['up0.up.1.weight'])
        if name == 'bias_up0':
            new_model_state_dict[name].copy_(pretrained_weights['up0.up.1.bias'])
        if name == 'weight_last_tr':
            new_model_state_dict[name].copy_(pretrained_weights['last_Conv.0.weight'])
        if name == 'bias_last_tr':
            new_model_state_dict[name].copy_(pretrained_weights['last_Conv.0.bias'])
        if name == 'weight_last_c':
            new_model_state_dict[name].copy_(pretrained_weights['last_Conv.3.weight'])
        if name == 'bias_last_c':
            new_model_state_dict[name].copy_(pretrained_weights['last_Conv.3.bias'])
        if 'norm' in name:
            if 'up0' in name:
                new_model_state_dict[name].copy_(pretrained_weights[name.replace('norm', 'up.2')])
            if 'last' in name:
                new_model_state_dict[name].copy_(pretrained_weights[name.replace('norm', '1')])
        if 'norm1' in name:
            new_model_state_dict[name].copy_(pretrained_weights[name.replace('norm1', 'up0.up.2')])
        if 'norm2' in name:
            new_model_state_dict[name].copy_(pretrained_weights[name.replace('norm2', 'last_Conv.1')])

    new_model.load_state_dict(new_model_state_dict)

def extract_halo(tensor):
    return {
        "up":        tensor[:, :, 0, :].contiguous(),
        "down":      tensor[:, :, -1, :].contiguous(),
        "left":      tensor[:, :, :, 0].contiguous(),
        "right":     tensor[:, :, :, -1].contiguous(),
        "upleft":    tensor[:, :, 0, 0].contiguous(),
        "upright":   tensor[:, :, 0, -1].contiguous(),
        "downleft":  tensor[:, :, -1, 0].contiguous(),
        "downright": tensor[:, :, -1, -1].contiguous(),
    }

def allocate_halo_recv_buffers(send_buffers):
    return {k: torch.zeros_like(v) for k, v in send_buffers.items()}

def get_neighbor_rank(row, col, dy, dx, split_y, split_x):
    ny = row + dy
    nx = col + dx
    if 0 <= ny < split_y and 0 <= nx < split_x:
        return ny * split_x + nx
    return None

def halo_exchange_2d(
    send_bufs,
    recv_bufs,
    row,
    col,
    split_y,
    split_x,
):
    reqs = []
    rank = dist.get_rank()
    for name, (dy, dx) in DIRECTIONS.items():
        op_rank = get_neighbor_rank(row, col, dy, dx, split_y, split_x)
        recv_name = OPPOSITE[name]
        if op_rank is not None:
            if rank < op_rank:
                reqs.append(dist.irecv(recv_bufs[recv_name], src=op_rank))
                reqs.append(dist.isend(send_bufs[name], dst=op_rank))
            else:
                reqs.append(dist.isend(send_bufs[name], dst=op_rank))
                reqs.append(dist.irecv(recv_bufs[recv_name], src=op_rank))


    for r in reqs:
        r.wait()

def apply_halo_to_padded_input(
    padded_input,
    halo_recv,
    row,
    col,
    split_y,
    split_x,
    padding,
):
    rank = dist.get_rank()
    
    N, C, H, W = padded_input.shape

    for name, (dy, dx) in DIRECTIONS.items():
        ny = row + dy
        nx = col + dx

        if not (0 <= ny < split_y and 0 <= nx < split_x):
            continue

        h_slice, w_slice = HALO_PLACEMENT[name](padding, H, W)

        buf = halo_recv[name]

        if buf.dim() == 2:          # (N, C) -> corner
            buf = buf.unsqueeze(2).unsqueeze(3)
        elif buf.dim() == 3:
            if dy != 0:             # up/down: (N, C, W) -> H 
                buf = buf.unsqueeze(2)
            else:                   # left/right: (N, C, H) -> W 
                buf = buf.unsqueeze(3)

        padded_input[:, :, h_slice, w_slice] = buf


def scatter_slices(global_rank, x, split, device_list):
    local_rank = global_rank % (len(device_list))
    if global_rank == 0:
        B, C, H, W = x.size()
        split_y, split_x = split

        split_H = H // split_y
        split_W = W // split_x
        slice_list = []
        shape_tensor = torch.tensor((B, C, split_H, split_W), device=device_list[local_rank], dtype=torch.int)
        dist.broadcast(shape_tensor, src=0)
    else:
        shape_tensor = torch.zeros(4, device=device_list[local_rank], dtype=torch.int)
        dist.broadcast(shape_tensor, src=0)
        B, C, split_H, split_W = shape_tensor.tolist()
        slice_list = None
    if global_rank == 0:
        for i in range(split_y):
            for j in range(split_x):
                slice = x[:, :, 
                            i*split_H:(i+1)*split_H, 
                            j*split_W:(j+1)*split_W].contiguous()
                slice_list.append(slice)
    local_slice = torch.empty((B, C, split_H, split_W), device=device_list[local_rank])
    dist.scatter(local_slice, scatter_list=slice_list, src=0)
    return local_slice

def gather_slices(global_rank, local_slice, split, device_list):
    B, C, split_H, split_W= local_slice.size()
    split_y, split_x = split
    worldsize = split_x * split_y
    size = split_H * split_y
    local_rank = global_rank % (len(device_list))
    if global_rank == 0:
        gathered_slices = [torch.empty((B, C, split_H, split_W), 
                                    device=device_list[local_rank]) 
                                    for i in range(worldsize)]
        dist.gather(local_slice, gather_list=gathered_slices, dst=0)
        output = torch.empty((B, C, size, size), device=device_list[local_rank])
        for i in range(split_y):
            for j in range(split_x):
                output[:, :, 
                       i*split_H:(i+1)*split_H, 
                       j*split_W:(j+1)*split_W] = gathered_slices[i*split_x + j]
        return output
    else:
        dist.gather(local_slice, gather_list=None, dst=0)
        return None      

class Slices:
    def __init__(
        self,
        device: torch.device,
    ):
        self.row = None
        self.col = None
        self.split = None

        self.output = None
        self.avg = None
        self.var = None
        self.device = device
        self.world_size = None
    def set_neighbor(self, direction: str, neighbor: Optional['Slices']):
        assert direction in self.neighbors, f"Invalid direction: {direction}"
        self.neighbors[direction] = neighbor
    
    def get_average(self) -> torch.Tensor:
        avg = torch.mean(self.output, dim=(1, 2, 3), keepdim=True)
        self.avg = avg
        return avg
    
    def get_variance(self) -> torch.Tensor:
        var = torch.mean(torch.square(self.output - self.avg), dim=(1, 2, 3), keepdim=True)
        return var

    def dist_normalize(self, world_size: int):
        avg = self.get_average()
        dist.all_reduce(avg, op=dist.ReduceOp.SUM)
        avg /= world_size

        var = self.get_variance()
        dist.all_reduce(var, op=dist.ReduceOp.SUM)
        var /= world_size

        self.output = (self.output - avg) / torch.sqrt(var + 1e-5)

    def self_normalize(self):
        avg = torch.mean(self.output, dim=(1, 2, 3), keepdim=True)
        var = torch.mean(torch.square(self.output - avg), dim=(1, 2, 3), keepdim=True)
        self.output = (self.output - avg) / torch.sqrt(var + 1e-5)

    def assign_input(self, input: torch.Tensor):
        self.input = input
        self.output = None
        self.avg = None

class DownsampleSlices(Slices):
    def __init__(
        self,
        device: torch.device,
        weight: Optional[torch.Tensor] = None,
        weight_0: Optional[torch.Tensor] = None,
        bias_0: Optional[torch.Tensor] = None,
        stride: int = 1,
        padding: int = 1
    ):
        super(DownsampleSlices, self).__init__(device)
        self.output_list = []

        self.weight = weight.to(device) if weight is not None else None
        self.weight_0 = weight_0.to(device) if weight_0 is not None else None
        self.bias_0 = bias_0.to(device) if bias_0 is not None else None
        self.stride = stride
        self.padding = padding

        self.pool = nn.AvgPool2d(2, 2)
        self.lrelu = nn.LeakyReLU(0.2, True)
    

    def halo_exchange(self) -> torch.Tensor:
        padding = self.padding
        input = self.input
        padded_input = F.pad(input, (padding, padding, padding, padding))

        if self.split == 1:
            return padded_input
        split_y, split_x = self.split
        
        row = self.row
        col = self.col

        halo_send = extract_halo(input)
        halo_recv = allocate_halo_recv_buffers(halo_send)

        halo_exchange_2d(
            halo_send, halo_recv,
            row, col, split_y, split_x
        )

        apply_halo_to_padded_input(
            padded_input, halo_recv,
            row, col, split_y, split_x, padding
        )
        
        return padded_input.contiguous()

    def conv(self, is_first: bool = False):
        padded_input = self.halo_exchange()

        if is_first:
            self.output = F.conv2d(padded_input, self.weight_0, bias=self.bias_0, stride = self.stride, padding = 0)
        else:
            self.output = F.conv2d(padded_input, self.weight, stride = self.stride, padding = 0)
        
    def assign_input(self, input: torch.Tensor):
        self.input = input
        self.output = None
        self.avg = None
        self.output_list = [self.input]

    
    def synchronize(self):
        self.output_list.append(self.output)
        self.input = self.lrelu(self.pool(self.output)) if self.output.size(2) > 1 else None
         
class UpsampleSlices(Slices):
    def __init__(
        self,
        device: torch.device,
        weight: Optional[torch.Tensor] = None,
        weight_0: Optional[torch.Tensor] = None,
        bias_0: Optional[torch.Tensor] = None,
        weight_last_convtr: Optional[torch.Tensor] = None,
        bias_last_convtr: Optional[torch.Tensor] = None,
        weight_last_conv: Optional[torch.Tensor] = None,
        bias_last_conv: Optional[torch.Tensor] = None,
        stride: int = 2,
        padding: int = 1,
        ch1: int = 48,
        ch2: int = 6
    ):
        super(UpsampleSlices, self).__init__(device)

        self.weight = weight.to(device) if weight is not None else None
        self.weight_0 = weight_0.to(device) if weight_0 is not None else None
        self.bias_0 = bias_0.to(device) if bias_0 is not None else None
        self.weight_last_convtr = weight_last_convtr.to(device) if weight_last_convtr is not None else None
        self.bias_last_convtr = bias_last_convtr.to(device) if bias_last_convtr is not None else None
        self.weight_last_conv = weight_last_conv.to(device) if weight_last_conv is not None else None
        self.bias_last_conv = bias_last_conv.to(device) if bias_last_conv is not None else None
        self.stride = stride
        self.padding = padding

        self.relu = nn.ReLU(True)
        self.norm_0 = nn.BatchNorm2d(ch1)
        self.norm_last = nn.BatchNorm2d(ch2)
        self.tanh = nn.Tanh()
    
    def assign_input(self, input:torch.Tensor, input_list: List[torch.Tensor]):
        self.input = torch.cat([input,self.relu(input_list[-1])], dim=1)
        input_list.pop()
        self.dilate_input(stride=2)
        self.input_list = input_list
        self.output = None
        self.avg = None
        
    def dilate_input(self,stride=2):
        B, C, H, W = self.input.shape

        dilated_input = torch.zeros(B, C, 
                                    H * stride - stride + 1, 
                                    W * stride - stride + 1, 
                                    device=self.device)
        
        dilated_input[:, :, ::stride, ::stride] = self.input
        self.dilated_input = dilated_input

    def halo_exchange(self, kernel_size: int = 4 ) -> torch.Tensor:
        real_padding = kernel_size - 2
        padded_input = F.pad(self.dilated_input, (real_padding, real_padding, real_padding, real_padding))
        if self.split == 1:
            return padded_input
        split_y, split_x = self.split
        
        row = self.row
        col = self.col
        halo_size = 1

        halo_send = extract_halo(self.dilated_input)
        halo_recv = allocate_halo_recv_buffers(halo_send)

        halo_exchange_2d(
            halo_send, halo_recv,
            row, col, split_y, split_x
        )

        apply_halo_to_padded_input(
            padded_input, halo_recv,
            row, col, split_y, split_x, real_padding
        )
        
        return padded_input.contiguous()

    def conv(self):
        padded_input = self.halo_exchange()
        self.output = F.conv2d(padded_input, self.weight, stride=1, padding=0)
    
    def conv_0(self):
        padded_input = self.halo_exchange(kernel_size=3)
        self.output = F.conv2d(padded_input, self.weight_0, bias=self.bias_0, stride=1, padding=0)
        self.output = self.norm_0(self.output)

    def conv_last(self)->torch.Tensor:
        padded_input = self.halo_exchange(kernel_size=3)
        self.output = F.conv2d(padded_input, self.weight_last_convtr, bias=self.bias_last_convtr, stride=1, padding=0)
        norm_output = self.norm_last(self.output)
        tanh_input = self.tanh(norm_output)
        output = F.conv2d(tanh_input, self.weight_last_conv, bias=self.bias_last_conv, stride=1, padding=0)
        return output


    def synchronize(self,stride=2): 
        self.output = self.relu(self.output)

        if len(self.input_list) > 1 or self.input_list[-1].size(2) > 64:
            self.input = torch.cat([self.output, self.relu(self.input_list[-1])], dim=1) 
            self.input_list.pop()
            self.dilate_input(stride) 

    def synchronize_last(self):
        self.input = torch.cat([self.output, self.input_list[-1]], dim=1)
        # self.input_list.pop()
        self.dilate_input(stride=1)
    
class UNet(nn.Module):
    def __init__(self, global_rank, kc, inc, ouc, device_list, split):
        super(UNet, self).__init__()
        self.device_list = device_list
        split_y, split_x = split
        self.split = split
        self.world_size = split_x*split_y
        assert (split_x & (split_x - 1)) == 0, "split_x must be a power of 2 but got {}".format(split_x)
        assert (split_y & (split_y - 1)) == 0, "split_y must be a power of 2 but got {}".format(split_y)
        print("input size should be larger than ", max(split) * 64, "(split * 64)")
        
        self.SLURM_node_rank   = int(os.environ["SLURM_NODEID"])     
        self.SLURM_world_size  = int(os.environ["SLURM_NNODES"])     

        assert len(device_list) * self.SLURM_world_size == split_y * split_x, "Device count must match split, but got {} for len(devices),{} for SLURM_world_size, {} for split".format(len(device_list), self.SLURM_world_size, split)
        self.global_rank = global_rank
        self.device = device_list[global_rank % len(device_list)]
        self.down_slice = DownsampleSlices(self.device)
        self.up_slice = UpsampleSlices(self.device,ch1=kc, ch2=inc)
        
        if global_rank == 0:
            self.down_slice_0 = DownsampleSlices(device_list[0])
            self.up_slices_0 = UpsampleSlices(device_list[0], ch1=kc, ch2=inc)
        self._assign_location()

        self.weight_s0 = nn.Parameter(torch.zeros(1*kc, inc, 3, 3))
        self.bias_s0 = nn.Parameter(torch.zeros(1*kc))
        
        self.weight_s  = nn.Parameter(torch.zeros(1*kc, 1*kc, 3, 3))
        
        self.weight_up = nn.Parameter(torch.zeros(2*kc, 1*kc, 4, 4))

        self.weight_up0 = nn.Parameter(torch.zeros(2*kc, 1*kc, 3, 3))
        self.bias_up0 = nn.Parameter(torch.zeros(1*kc))
        self.norm1 = nn.BatchNorm2d(kc)
        
        self.weight_last_tr = nn.Parameter(torch.zeros(kc+inc, 1*kc, 3, 3))
        self.bias_last_tr = nn.Parameter(torch.zeros(1*kc))
        self.weight_last_c = nn.Parameter(torch.zeros(ouc, 1*kc, 1, 1))
        self.bias_last_c = nn.Parameter(torch.zeros(ouc))
        self.norm2 = nn.BatchNorm2d(kc)
    def _assign_location(self):
   
        row = self.global_rank // self.split[1] 
        col = self.global_rank % self.split[1]

        self.down_slice.row = row
        self.down_slice.col = col
        self.down_slice.split = self.split
        self.down_slice.world_size = self.world_size
        self.up_slice.row = row
        self.up_slice.col = col
        self.up_slice.split = self.split
        self.up_slice.world_size = self.world_size
        if self.global_rank == 0: 
            self.down_slice_0.split = 1
            self.up_slices_0.split = 1
    
    def load_weights(self,cpkt):
        initialize_model_with_pretrained_weights(self, cpkt)
        weight_up = self.weight_up.flip(2).flip(3).transpose(1, 0)
        weight_up0 = self.weight_up0.flip(2).flip(3).transpose(1, 0)
        weight_last_tr = self.weight_last_tr.flip(2).flip(3).transpose(1, 0)
        if self.global_rank == 0:
            self.down_slice_0.weight = self.weight_s.to(self.down_slice_0.device).detach().clone()
            self.up_slices_0.weight = weight_up.to(self.up_slices_0.device).detach().clone()

       
        self.down_slice.weight = self.weight_s.to(self.device).detach().clone()
        self.down_slice.weight_0 = self.weight_s0.to(self.device).detach().clone()
        self.down_slice.bias_0 = self.bias_s0.to(self.device).detach().clone()

 
        
        self.up_slice.weight = weight_up.to(self.device).detach().clone()
        self.up_slice.weight_0 = weight_up0.to(self.device).detach().clone()
        self.up_slice.bias_0 = self.bias_up0.to(self.device).detach().clone()
        self.up_slice.weight_last_convtr = weight_last_tr.to(self.device).detach().clone()
        self.up_slice.bias_last_convtr = self.bias_last_tr.to(self.device).detach().clone()
        self.up_slice.weight_last_conv = self.weight_last_c.to(self.device).detach().clone()
        self.up_slice.bias_last_conv = self.bias_last_c.to(self.device).detach().clone()
        self.up_slice.norm_0 =  copy.deepcopy(self.norm1).to(self.device)
        self.up_slice.norm_last = copy.deepcopy(self.norm2).to(self.device)
        self.up_slice.norm_0.eval()
        self.up_slice.norm_last.eval()
    
    def _unet_dist(self, input: torch.Tensor):
        with torch.no_grad():
            world_size = self.world_size
            split_y, split_x= self.split
            size = input.size(2) * split_y
            layer_num = 0
            while (1 << layer_num) < size:
                layer_num += 1
            self.down_slice.assign_input(input)
            self.down_slice.conv(is_first=True)
            self.down_slice.synchronize()
            for i in range(layer_num):
                self.down_slice.conv()
                self.down_slice.dist_normalize(world_size)
                self.down_slice.synchronize()
                _, _, temp_h,temp_w = self.down_slice.input.size()
                if temp_h*split_y <= 64 or min(temp_h, temp_w) <= 4:
                    inter_layer_num = 0
                    while (1 << inter_layer_num) < temp_h*split_y:
                        inter_layer_num += 1
                    break
            inter_input = gather_slices(self.global_rank, self.down_slice.input, self.split, self.device_list)
            if self.global_rank == 0:
                self.down_slice_0.assign_input(inter_input)
                for i in range(inter_layer_num + 1):
                    self.down_slice_0.conv()
                    self.down_slice_0.self_normalize()
                    self.down_slice_0.synchronize()

                self.up_slices_0.assign_input(self.down_slice_0.output, self.down_slice_0.output_list)
                for i in range(inter_layer_num + 1):
                    self.up_slices_0.conv()
                    self.up_slices_0.self_normalize()
                    self.up_slices_0.synchronize()

            inter_output = scatter_slices(self.global_rank, 
                                          self.up_slices_0.output if self.global_rank == 0 else None,
                                          self.split, self.device_list)
            self.up_slice.assign_input(inter_output, self.down_slice.output_list)

            for i in range(layer_num - inter_layer_num - 1):
                self.up_slice.conv()
                self.up_slice.dist_normalize(world_size)
                if i == layer_num - inter_layer_num - 2:
                    self.up_slice.synchronize(stride=1)
                else:
                    self.up_slice.synchronize()

            self.up_slice.conv_0()
            self.up_slice.synchronize_last()
            last_conv_output = self.up_slice.conv_last()

            local_output = torch.where(last_conv_output >= 0, torch.exp(last_conv_output)-1, -torch.exp(-last_conv_output)+1)
            output = gather_slices(self.global_rank, local_output, self.split, self.device_list)
            return output


    def forward(self, x):        
        x = x.to(self.device_list[0]) 
        shared_output = torch.empty_like(x)
        shared_output.share_memory_()
        mp.spawn(
            self._unet_dist,
            args=(x,shared_output,),
            nprocs=len(self.device_list),
            join=True
        )
        output = shared_output.to(self.device_list[0])
        return output

