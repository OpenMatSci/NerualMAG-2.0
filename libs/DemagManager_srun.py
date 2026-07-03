import os
import time
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
import subprocess

class DemagManager:
    def __init__(self, device, input_shape, FDMW_rank):
        """
        device: cuda device string
        input_shape: (C, H, W, T)
        """
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.device = torch.device(device)

        self.input_shape = input_shape
        H, W, T = self.input_shape
        assert H % self.world_size == 0
        assert W % self.world_size == 0

        self.FDMW_col = FDMW_rank.to(device=self.device)


    def DistDemagFFT(self, input_tensor: torch.Tensor):

        FDMW_col = self.FDMW_col
        H, W, T = self.input_shape
        H_local = H // self.world_size

        W_local = W // self.world_size
        T_r = T//2+1

        X_local = torch.fft.rfft(input_tensor, dim=3)     # [3, H_local, W, T_r] complex64
        X_local = torch.fft.fft(X_local, dim=2)      # [3, H_local, W, T_r] complex64
        # reshape 为 [3, H_local, world_size, W_local, T_r]
        X_local = X_local.view(3, H_local, self.world_size, W_local, T_r)
        # 调整到 [world_size, 3, H_local, W_local, T_r]
        X_local = X_local.permute(2, 0, 1, 3, 4)
        # self.logger.log(1)
        X_recv = torch.empty_like(X_local)
        dist.all_to_all_single(X_recv, X_local)
        X_recv = X_recv.permute(1, 0, 2, 3, 4).reshape(3, H, W_local, T_r)
        # self.logger.log(2)

        X_recv = torch.fft.fft(X_recv, dim=1)   # [3, H, W_local, T_r]
        # self.logger.log(3)

        FH_local = -torch.einsum("mnxyc,nxyc->mxyc", FDMW_col, X_recv)    # [3, H, W_local, T_r]
        # self.logger.log(4)
        FH_local = torch.fft.ifft(FH_local, dim=1)
        # self.logger.log(5)

        FH_local = FH_local.view(3, self.world_size, H_local, W_local, T_r)            # [3, world_size, H_local, W_local, T_r]
        FH_local = FH_local.permute(1, 0, 2, 3, 4)          # [world_size, 3, H_local, W_local, T_r]
        FH_recv = torch.empty_like(FH_local)
        # self.logger.log(6)

        dist.all_to_all_single(FH_recv, FH_local)
        FH_recv = FH_recv.permute(1, 2, 0, 3, 4).reshape(3, H_local, W, T_r)
        # self.logger.log(7)

        FH_recv = torch.fft.ifft(FH_recv, dim=2) # [3, H_local, W, T_r], complex64
        # self.logger.log(8)


        # 在 T 维做 irfft (complex -> real)
        Hd_local = torch.fft.irfft(FH_recv, n=T, dim=3)   # [3, H_local, W, T], float32
        # self.logger.log(9)

        # # self.logger.log(f"After local irFFT")
        # if self.rank == 0:
        #     gather_list = [
        #             torch.empty(3, H_local, W, T, dtype=Hd_local.dtype, device=self.device)
        #             for _ in range(self.world_size)
        #         ]
        # dist.gather(Hd_local, gather_list=gather_list if self.rank == 0 else None, dst=0)
        # if self.rank == 0:
        #     Hd = torch.cat(gather_list, dim=1).contiguous()   # [C, H, W, T]
        #     X = torch.load("/data/home/caiyq/NeuralMAG_new/libs/Demag_input_tensor_1024.pt").to(device=self.device)
        #     FM = torch.fft.rfftn(X, dim=(1,2,3)) 
        #     FH = torch.zeros(3, H, W, T//2+1,
        #               dtype=torch.complex64, device=self.device )
        #     for m in range(3):
        #         for n in range(3):
        #             FH[m] -= self.FDMW[m,n] * FM[n]
        #     H = torch.fft.irfftn( FH, dim=(1,2,3) )
        #     err = (Hd - H).abs().max().item()
        #     print(f"分布式 rFFT vs torch.fft.rfftn 最大误差: {err:e}")
        #     return Hd
        return Hd_local


def main():

    C = 3
    H = 1024
    W = 1024
    T = 4

    # X = torch.randn((C, H, W, T), dtype=torch.float32, device=device_list[0])
    # torch.save(X, "Demag_input_tensor_1024.pt")
    rank = dist.get_rank()
    worldsize = dist.get_world_size()
    device = torch.device(f"cuda:{rank}") 
    X = torch.load("/data/home/caiyq//NeuralMAG_new/libs/Demag_input_tensor_1024.pt").to(device=device)

    X_local = X[:, rank* (H//worldsize):(rank+1)*(H//worldsize), :, :].contiguous()
    print(rank, X_local.shape)
    FDMW = torch.load("/data/home/caiyq/NeuralMAG_new/test/speed_skip/FDMW/FDMW_512_512.pt").to(device=device)
    FDMW_local = FDMW[:, :, :, rank* (W//worldsize):(rank+1)*(W//worldsize), :].contiguous()
    print(rank, FDMW_local.shape)
    manager = DemagManager(device, (H, W, T), FDMW_local)
    DemagManager.FDMW = FDMW
    manager.DistDemagFFT(X_local)
if __name__ == "__main__":
    hostnames = subprocess.check_output(["scontrol", "show", "hostnames", os.environ["SLURM_NODELIST"]])\
                        .decode().split()
    master_addr = hostnames[0]
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = "12355"
    rank = int(os.environ["SLURM_PROCID"])
    local_world_size = int(os.environ["SLURM_NTASKS"])
    local_rank = int(os.environ["SLURM_LOCALID"]) 

    SLURM_node_rank   = int(os.environ["SLURM_NODEID"])     
    SLURM_world_size  = int(os.environ["SLURM_NNODES"])     
    worldsize = local_world_size * SLURM_world_size

    dist.init_process_group(backend='nccl', rank=rank, world_size=worldsize)

    main()
    torch.cuda.synchronize()
    dist.destroy_process_group()