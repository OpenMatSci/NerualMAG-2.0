import os
import time
import torch
import torch.multiprocessing as mp
import torch.distributed as dist


class DistributedFFTManager:
    def __init__(self, device_list, input_shape):
        """
        device_list: ["cuda:0", "cuda:1",...]
        input_shape: (3, H, W, T)
        """
        self.device_list = device_list
        self.SLURM_node_rank   = int(os.environ["SLURM_NODEID"])     
        self.SLURM_world_size  = int(os.environ["SLURM_NNODES"])   

        self.world_size = len(device_list) * self.SLURM_world_size
        self.nproc = len(device_list)
        self.input_shape = input_shape

        # ----- shared memory -----
        self.input_flag = torch.zeros(1, dtype=torch.int8, device='cpu').share_memory_()
        self.output_flag = torch.zeros(1, dtype=torch.int8, device='cpu').share_memory_()
        H, W, T = input_shape
        self.input_shm = torch.empty((3, H, W, T), device=device_list[0])
        
        self.output_shm = torch.empty((3, H, W, T//2+1), dtype=torch.complex64,device=device_list[0])

        self.processes = []
        self._start_workers()

    # -------------------------------------------------
    #   启动 worker 进程
    # -------------------------------------------------
    def _start_workers(self):
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ["MASTER_PORT"] = "23456"

        for rank in range(self.nproc):
            p = mp.Process(
                target=self._worker_fn,
                args=(rank, self.world_size,
                      self.device_list,
                      self.input_flag,
                      self.output_flag,
                      self.input_shm if rank == 0 else torch.empty_like(self.input_shm, device=self.device_list[rank]),
                      self.output_shm if rank == 0 else None)
            )
            p.start()
            self.processes.append(p)


    @staticmethod
    def _worker_fn(rank, world_size, device_list,
                   input_flag, output_flag,
                   input_shm, output_shm):

        # -------- 初始化 NCCL 进程组 --------
        SLURM_node_rank   = int(os.environ["SLURM_NODEID"])     
        SLURM_world_size  = int(os.environ["SLURM_NNODES"])  
        local_rank = rank   
        global_rank = rank + SLURM_node_rank * world_size // SLURM_world_size
        torch.cuda.set_device(device_list[rank])
        dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size)

        device = torch.device(device_list[rank])

        _, H, W, T = input_shm.shape
        assert H % world_size == 0
        H_local = H // world_size

        W = W
        W_local = W // world_size
        T_r = T//2+1
        while True:

            # 等待输入就绪
            while input_flag.item() == 0:
                time.sleep(0.001)

            # -1: 主进程要求退出
            if input_flag.item() == -1:
                break

            # -------- rank0 → 广播输入 --------
            dist.broadcast(input_shm, src=0)

            # 本地对列方向 (dim=1, W轴) 做 1D FFT

            row_start = global_rank * H_local
            row_end   = (global_rank + 1) * H_local
            X_local = input_shm[:, row_start:row_end, :, :].contiguous()     # [3, H_local, W, T], float32
            
            X_local = torch.fft.rfft(X_local, dim=3)     # [3, H_local, W, T_r] complex64
            X_local = torch.fft.fft(X_local, dim=2)      # [3, H_local, W, T_r] complex64
            
            X_local = X_local.contiguous()

            # reshape 为 [3, H_local, world_size, W_local, T_r]
            X_view = X_local.view(3, H_local, world_size, W_local, T_r)

            # 调整到 [world_size, 3, H_local, W, T_r]
            X_perm = X_view.permute(2, 0, 1, 3, 4).contiguous()

            send = X_perm.reshape(-1).contiguous()
            recv = torch.empty_like(send)

            dist.all_to_all_single(recv, send)

            recv_view = recv.view(world_size, 3, H_local, W_local, T_r)

            X_col_slab = torch.cat([recv_view[i] for i in range(world_size)], dim=1).contiguous()

            Y_col_slab = torch.fft.fft(X_col_slab, dim=1).contiguous()

            gather_list = [
                torch.empty(3, H, W_local, T_r, dtype=Y_col_slab.dtype, device=device)
                for _ in range(world_size)
            ]
            dist.all_gather(gather_list, Y_col_slab)

            Y_dist_full = torch.cat(gather_list, dim=2).contiguous()   # [3, H, W, T]
            Y_dist_full = Y_dist_full[:, :, :W, :]

            # -------- rank0 拼成完整输出 --------
            if rank == 0:
                output_shm.copy_(Y_dist_full)
                output_flag.fill_(1)
                Y_ref = torch.fft.rfftn(input_shm, dim=(1,2,3)) 
                err = (Y_dist_full - Y_ref).abs().max().item()
                print(f"分布式 rFFT vs torch.fft.rfftn 最大误差: {err:e}")

        # 清理
        torch.cuda.synchronize()
        dist.destroy_process_group()
        torch.cuda.empty_cache()

    # -------------------------------------------------
    #   主进程提供 predict()
    # -------------------------------------------------
    def predict(self, X: torch.Tensor):
        """
        X: [H, W] float32 on cuda:0
        """
        self.input_shm.copy_(X)
        self.input_flag.fill_(1)

        # wait for finish
        while self.output_flag.item() == 0:
            time.sleep(0.001)

        self.output_flag.fill_(0)
        self.input_flag.fill_(0)

        return self.output_shm

    # -------------------------------------------------
    #   主进程关闭所有 worker
    # -------------------------------------------------
    def close(self):
        self.input_flag.fill_(-1)
        for p in self.processes:
            p.join()
        torch.cuda.empty_cache()

def main():
    device_list = [f"cuda:{i}" for i in range(4)]
    H = 1024
    W = 1024
    T = 2
    manager = DistributedFFTManager(device_list, (H, W, T))

    X = torch.randn((3, H, W, T), dtype=torch.float32, device=device_list[0])

    Y_dist = manager.predict(X)
    manager.close()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()