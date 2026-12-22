"""Single-node fluid-domain sharding with replicated thermal and structural domains."""
from contextlib import contextmanager
import os

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distributed


def active():
    return dist.is_initialized() and dist.get_world_size() > 1


def primary():
    return not active() or dist.get_rank() == 0


def size():
    return dist.get_world_size() if active() else 1


@contextmanager
def runtime(device):
    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        yield device
        return
    device = torch.device(device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("Domain parallelism supports CUDA-compatible devices and CPU/Gloo")
    dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        yield str(device)
    finally:
        dist.destroy_process_group()


def shard(total):
    ranks = size()
    if total < ranks:
        raise ValueError(f"Cannot split {total} fluid nodes across {ranks} ranks")
    if ranks == 1:
        return slice(0, total)
    rank = dist.get_rank()
    return slice(total * rank // ranks, total * (rank + 1) // ranks)


def sum_replicated(value):
    """Sum contributions to a replicated value, including its backward pass."""
    if not active():
        return value
    if torch.is_grad_enabled() and value.requires_grad:
        return distributed.all_reduce(value, op=dist.ReduceOp.SUM)
    value = value.clone()
    dist.all_reduce(value)
    return value


def take_fluid(local, global_indices, selection):
    if not active():
        return local[global_indices]
    relative = global_indices - selection.start
    owned = (relative >= 0) & (relative < len(local))
    values = local[relative.clamp(0, len(local) - 1)]
    return sum_replicated(torch.where(owned[:, None], values, 0))


def gather_fluid(local, total):
    """Reassemble small output fields in native node order for rank-zero export."""
    if not active():
        return local
    ranks = size()
    width = (total + ranks - 1) // ranks
    padded = local.new_zeros((width, local.shape[1]))
    padded[:len(local)] = local
    gathered = [torch.empty_like(padded) for _ in range(ranks)]
    dist.all_gather(gathered, padded)
    if primary():
        return torch.cat([
            part[:total * (rank + 1) // ranks - total * rank // ranks]
            for rank, part in enumerate(gathered)
        ])
    return None


def synchronize_gradients(model):
    if not active():
        return
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    packed = torch.cat([gradient.reshape(-1) for gradient in gradients])
    dist.all_reduce(packed)
    for gradient, values in zip(gradients, packed.split([gradient.numel() for gradient in gradients])):
        gradient.copy_(values.view_as(gradient))


def max_allocated(device):
    if torch.device(device).type != "cuda":
        return None
    peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device, dtype=torch.int64)
    if active():
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return peak.item()


def gather_queries(local, total, selection):
    """Reassemble a contiguous query shard with gradient propagation."""
    if not active():
        return local
    padded = torch.nn.functional.pad(local, (0, 0, selection.start, total - selection.stop))
    return sum_replicated(padded)
