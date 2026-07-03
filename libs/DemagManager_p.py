import os
import time
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
import torch.profiler as profiler

class DemagManager:
    def __init__(self, device_list, input_shape, FDMW):
        """
        device_list: ["cuda:0", "cuda:1",...]
        input_shape: (C, H, W, T)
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
        self.input_buffer = torch.empty((3, H, W, T), dtype=torch.float32, device=device_list[0])
        self.output_buffer = torch.empty((3, H, W, T), dtype=torch.float32, device=device_list[0])
        # self.FDMW = torch.empty((3, 3, H, W, T//2+1), dtype=torch.complex64,device=device_list[0])
        self.FDMW = FDMW.to(device=device_list[0])
        self.FH = torch.empty((3, H, W, T//2+1), dtype=torch.complex64,device=device_list[0])
        self.processes = []
        self._start_workers()

    # -------------------------------------------------
    #   启动 worker 进程
    # -------------------------------------------------
    def _start_workers(self):
        for rank in range(self.nproc):
            global_rank = rank + self.SLURM_node_rank * self.nproc
            p = mp.Process(
                target=self._worker_fn,
                args=(global_rank, self.world_size,
                      self.device_list,
                      self.input_flag,
                      self.output_flag,
                      self.input_buffer if global_rank == 0 else torch.empty_like(self.input_buffer, device=self.device_list[rank]),
                      self.FDMW if global_rank == 0 else torch.empty_like(self.FDMW, device=self.device_list[rank]),
                      self.output_buffer if rank == 0 else None)
            )
            p.start()
            self.processes.append(p)


    @staticmethod
    def _worker_fn(global_rank, world_size, device_list,
                   input_flag, output_flag,
                   input_buffer, FDMW, output_buffer):
        local_rank = global_rank % len(device_list)
        # -------- 初始化 NCCL 进程组 --------
        torch.cuda.set_device(device_list[local_rank])
        dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size)

        device = torch.device(device_list[local_rank])
        with profiler.profile(
                activities=[
                    profiler.ProfilerActivity.CPU,
                    profiler.ProfilerActivity.CUDA,
                    ],
                on_trace_ready=profiler.tensorboard_trace_handler(f'./log_rank_{global_rank}'),
                record_shapes=True,
                profile_memory=True,
                with_stack=True
        ) as p:
            _, H, W, T = input_buffer.shape
            assert H % world_size == 0
            H_local = H // world_size

            W_local = W // world_size
            T_r = T//2+1

            w_start = global_rank * W_local
            w_end   = (global_rank + 1) * W_local
            dist.broadcast(FDMW, src=0)
            FDMW_col = FDMW[:, :, :, w_start:w_end, :] 

            while True:

                # 等待输入就绪
                while input_flag.item() == 0:
                    time.sleep(0.001)

                # -1: 主进程要求退出
                if input_flag.item() == -1:
                    dist.barrier()
                    break

                # -------- rank0 → 广播输入 --------
                dist.broadcast(input_buffer, src=0)

                # 本地对列方向 (dim=1, W轴) 做 1D FFT

                row_start = global_rank * H_local
                row_end   = (global_rank + 1) * H_local
                X_local = input_buffer[:, row_start:row_end, :, :].contiguous()     # [3, H_local, W, T], float32
                
                X_local = torch.fft.rfft(X_local, dim=3)     # [3, H_local, W, T_r] complex64
                X_local = torch.fft.fft(X_local, dim=2)      # [3, H_local, W, T_r] complex64
                
                X_local = X_local.contiguous()

                # reshape 为 [3, H_local, world_size, W_local, T_r]
                X_view = X_local.view(3, H_local, world_size, W_local, T_r)

                # 调整到 [world_size, 3, H_local, W_local, T_r]
                X_perm = X_view.permute(2, 0, 1, 3, 4).contiguous()

                send = X_perm.reshape(-1).contiguous()
                recv = torch.empty_like(send)

                dist.all_to_all_single(recv, send)

                recv_view = recv.view(world_size, 3, H_local, W_local, T_r)

                X_col_slab = torch.cat([recv_view[i] for i in range(world_size)], dim=1).contiguous()    #[3, H, W_local, T_r]

                FM_col_slab = torch.fft.fft(X_col_slab, dim=1).contiguous()    # [3, H, W_local, T_r]

                FH_local = -torch.einsum("mnxyc,nxyc->mxyc", FDMW_col, FM_col_slab)    # [3, H, W_local, T_r]

                FH_local = FH_local.contiguous()
                FH_local = torch.fft.ifft(FH_local, dim=1).contiguous()
                
                FH_view = FH_local.view(3, world_size, H_local, W_local, T_r)            # [3, world_size, H_local, W_local, T_r]
                FH_perm = FH_view.permute(1, 0, 2, 3, 4).contiguous()                  # [world_size, 3, H_local, W_local, T_r]
                FH_send = FH_perm.reshape(-1).contiguous()

                FH_recv = torch.empty_like(FH_send)
                dist.all_to_all_single(FH_recv, FH_send)
                recv_view = FH_recv.view(world_size, 3, H_local, W_local, T_r)    # [world_size, 3, H_local, W_local, T_r]

                FH_row_local = torch.cat([recv_view[i] for i in range(world_size)], dim=2).contiguous()  # [3, H_local, W, T_r]

                # 在 W 维做 inverse FFT (c2c)
                FH_row_local = torch.fft.ifft(FH_row_local, dim=2).contiguous()  # [3, H_local, W, T_r], complex64

                # 在 T 维做 irfft (complex -> real)
                Hd_local = torch.fft.irfft(FH_row_local, n=T, dim=3)   # [3, H_local, W, T], float32
                if global_rank == 0:
                    gather_list = [
                            torch.empty(3, H_local, W, T, dtype=Hd_local.dtype, device=device)
                            for _ in range(world_size)
                        ]
                dist.gather(Hd_local, gather_list=gather_list if global_rank == 0 else None, dst=0)
                # -------- rank0 拼成完整输出 --------
                if global_rank == 0:
                    Hd = torch.cat(gather_list, dim=1).contiguous()   # [C, H, W, T]
                    output_buffer.copy_(Hd)
                    output_flag.fill_(1)
                    # FM = torch.fft.rfftn(input_buffer, dim=(1,2,3)) 
                    # FH = torch.zeros(3, H, W, T//2+1,
                    #           dtype=torch.complex64, device=device )
                    # for m in range(3):
                    #     for n in range(3):
                    #         FH[m] -= FDMW[m,n] * FM[n]
                    # H = torch.fft.irfftn( FH, dim=(1,2,3) )
                    # err = (Hd - H).abs().max().item()
                    # print(f"分布式 rFFT vs torch.fft.rfftn 最大误差: {err:e}")

                p.step()
        # 清理
        torch.cuda.synchronize()
        dist.destroy_process_group()
        torch.cuda.empty_cache()

    # -------------------------------------------------
    #   主进程提供 
    # -------------------------------------------------
    def DistDemagFFT(self, X: torch.Tensor):
        """
        X: [H, W] float32 on cuda:0
        """
        self.input_buffer.copy_(X)
        self.input_flag.fill_(1)

        # wait for finish
        while self.output_flag.item() == 0:
            time.sleep(0.001)

        self.output_flag.fill_(0)
        self.input_flag.fill_(0)

        return self.output_buffer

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
    C = 3
    H = 128
    W = 128
    T = 4

    X = torch.randn((C, H, W, T), dtype=torch.float32, device=device_list[0])
    FDMW = torch.randn((3, 3, H, W, T//2+1), dtype=torch.complex64, device=device_list[0])

    manager = DemagManager(device_list, (H, W, T), FDMW)
    Y_dist = manager.DistDemagFFT(X)
    manager.close()
if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()