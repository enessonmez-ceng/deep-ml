import torch
from typing import List

def log_softmax(scores: List[float]) -> torch.Tensor:
    """
    Compute the log-softmax of a 1D list of scores using PyTorch.
    Args:
        scores: list of floats
    Returns:
        torch.Tensor of log-softmax values
    """
    # Your code here
    x = torch.tensor(scores, dtype = torch.float32)
    x_max = torch.max(x)
    return x - x_max - torch.sum(torch.exp(x-x_max)).log()