import torch

def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x
    using PyTorch autograd.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    # Your code here - use autograd!
    x_s = torch.tensor(x, requires_grad = True)
    x_t = torch.tensor(x, requires_grad = True)
    x_r = torch.tensor(x, requires_grad = True)
    
    sigmoid = torch.sigmoid(x_s)
    tanh = torch.tanh(x_t)
    relu = torch.relu(x_r)

    sigmoid.backward()
    tanh.backward()
    relu.backward()

    return {
        'sigmoid' : x_s.grad.item(),
        'tanh' : x_t.grad.item(),
        'relu' : x_r.grad.item()
    }