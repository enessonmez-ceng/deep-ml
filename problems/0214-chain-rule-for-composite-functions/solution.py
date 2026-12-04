import torch

def compute_chain_rule_gradient(functions: list[str], x: float) -> float:
    """
    Compute derivative of composite functions using chain rule.
    
    Args:
        functions: List of function names (applied right to left)
                  Available: 'square', 'sin', 'exp', 'log'
        x: Point at which to evaluate derivative
    
    Returns:
        Derivative value at x
    
    Example:
        ['sin', 'square'] represents sin(x²)
        ['exp', 'sin', 'square'] represents exp(sin(x²))
    """
    # Your code here
    derivatives = {
        'sin' : lambda x : torch.cos(x),
        'exp' : lambda x : torch.exp(x),
        'log' : lambda x : 1/x,
        'square' : lambda x : 2*x
    }
    operands = {
        'sin' : lambda x : torch.sin(x),
        'exp' : lambda x : torch.exp(x),
        'log' : lambda x : torch.log(x),
        'square' : lambda x : x**2
    }
    x = torch.tensor(x)
    # forward pass
    inputs = []
    curr = x
    for f in reversed(functions):
        inputs.append(curr)
        curr = operands[f](curr)

    # backward 
    der = 1.0
    for f,val in zip(reversed(functions),inputs):
        der *= derivatives[f](val)
    return der