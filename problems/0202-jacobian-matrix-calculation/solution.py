import torch

def jacobian_matrix(f, x: list[float], h: float = 1e-5) -> torch.Tensor:
    """
    Compute the Jacobian matrix using numerical differentiation.
    
    Args:
        f: Function that takes a list and returns a list
        x: Point at which to evaluate the Jacobian
        h: Step size for finite differences
    
    Returns:
        Jacobian matrix as torch.Tensor
    """
    m = len(f(x))
    n = len(x)

    matrix = torch.zeros((m,n) ,dtype = torch.float64)
    sec = torch.tensor(f(x) , dtype=torch.float64)
    for i in range(len(x)):
        
        x[i] += h
        first = torch.tensor(f(x) , dtype=torch.float64)
        x[i] -= h
        
        matrix[: , i] = (first-sec)/h
    return matrix