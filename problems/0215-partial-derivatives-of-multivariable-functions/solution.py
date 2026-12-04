import torch

def compute_partial_derivatives(func_name: str, point: tuple[float, ...]) -> torch.Tensor:
    """
    Compute partial derivatives of multivariable functions using PyTorch autograd.
    
    Args:
        func_name: Function identifier
            'poly2d': f(x,y) = x^2*y + x*y^2
            'exp_sum': f(x,y) = e^(x+y)
            'product_sin': f(x,y) = x*sin(y)
            'poly3d': f(x,y,z) = x^2*y + y*z^2
            'squared_error': f(x,y) = (x-y)^2
        point: Point (x, y) or (x, y, z) at which to evaluate
    
    Returns:
        Tensor of partial derivatives [df/dx, df/dy, ...] at point
    """
    functions = {
        'poly2d': lambda t : (t[0]**2 )* t[1] + t[0]*(t[1]**2),
        'exp_sum': lambda t : torch.exp(t[0]+t[1]),
        'product_sin': lambda t : t[0]*torch.sin(t[1]),
        'poly3d': lambda t : (t[0]**2)*t[1] + t[1]*(t[2]**2),
        'squared_error': lambda t : (t[0] - t[1])**2     
    }
    x = torch.tensor(point, requires_grad = True)
    y = functions[func_name](x)
    y.backward()

    return x.grad
    

