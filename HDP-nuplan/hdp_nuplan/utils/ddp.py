import os
import torch
import torch.distributed as dist
from torch.distributed import init_process_group
import subprocess


def ddp_setup_universal(verbose=False, args=None):
       if args.ddp == False:
              print(f"do not use ddp, train on GPU 0")
              return 0, 0, 1
       
       if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
              rank = int(os.environ["RANK"])
              world_size = int(os.environ['WORLD_SIZE'])
              gpu = int(os.environ['LOCAL_RANK'])
              # os.environ['MASTER_PORT'] = str(getattr(args, 'port', '29529'))
              # os.environ["MASTER_ADDR"] = "localhost"
       elif 'SLURM_PROCID' in os.environ:
              rank = int(os.environ['SLURM_PROCID'])
              gpu = rank % torch.cuda.device_count()
              world_size = int(os.environ['SLURM_NTASKS'])
              node_list = os.environ['SLURM_NODELIST']
              num_gpus = torch.cuda.device_count()
              addr = subprocess.getoutput(f'scontrol show hostname {node_list} | head -n1')
              os.environ['MASTER_PORT'] = str(args.port)
              os.environ['MASTER_ADDR'] = addr
       else:
              print("Not using DDP mode")
              return 0, 0, 1

       os.environ['WORLD_SIZE'] = str(world_size)
       os.environ['LOCAL_RANK'] = str(gpu)
       os.environ['RANK'] = str(rank)              

       torch.cuda.set_device(gpu)
       dist_backend = 'nccl'
       dist_url = "env://"
       print('| distributed init (rank {}): {}, gpu {}'.format(rank, dist_url, gpu), flush=True)
       init_process_group(backend=dist_backend, world_size=world_size, rank=rank)
       torch.distributed.barrier()
       if verbose:
              setup_for_distributed(rank == 0)
       return rank, gpu, world_size


def setup_for_distributed(is_master):
       """
       This function disables printing when not in master process
       """
       import builtins as __builtin__
       builtin_print = __builtin__.print

       def print(*args, **kwargs):
              force = kwargs.pop('force', False)
              if is_master or force:
                     builtin_print(*args, **kwargs)

       __builtin__.print = print


def get_world_size():
       if not is_dist_avail_and_initialized():
              return 1
       return dist.get_world_size()


def get_rank():
       if not is_dist_avail_and_initialized():
              return 0
       return dist.get_rank()


def get_model(model, use_ddp):
       if use_ddp:
              return model.module
       else:
              return model


def is_dist_avail_and_initialized():
       if not dist.is_available():
              return False
       if not dist.is_initialized():
              return False
       return True



def reduce_and_average_losses(loss_dict, device):
    if not dist.is_available() or not dist.is_initialized():
        # single process fallback
        return {
            k: (float(v.detach().item()) if torch.is_tensor(v) else float(v))
            for k, v in loss_dict.items()
        }

    world_size = dist.get_world_size()
    reduced = {}

    # sort keys for deterministic order across ranks
    for key in sorted(loss_dict.keys()):
        value = loss_dict[key]

        if torch.is_tensor(value):
            if value.numel() == 1:
                loss_tensor = value.detach().to(device=device, dtype=torch.float32)
            else:
                loss_tensor = value.detach().mean().to(device=device, dtype=torch.float32)
        else:
            loss_tensor = torch.tensor(float(value), device=device, dtype=torch.float32)

        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        reduced[key] = (loss_tensor / world_size).item()

    return reduced