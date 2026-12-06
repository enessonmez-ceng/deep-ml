import torch
import math
def GeLU(x: torch.Tensor) -> torch.Tensor:
    # Your code here
    return 0.5*x*(1+torch.tanh(math.sqrt(2/math.pi)*(x + 0.044715*x**3)))