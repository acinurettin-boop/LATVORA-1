"""Tensor operations shared by the model heads on DirectML and native backends."""
import torch


def finite_values(x):
    """torch.nan_to_num without the DirectML host fallback."""
    if x.device.type != "privateuseone":
        return torch.nan_to_num(x)
    limit = torch.finfo(x.dtype).max
    return torch.where(x != x, 0., x.clamp(-limit, limit))


def log_sigmoid(x):
    if x.device.type == "privateuseone":
        return -torch.nn.functional.softplus(-x)
    return torch.nn.functional.logsigmoid(x)
