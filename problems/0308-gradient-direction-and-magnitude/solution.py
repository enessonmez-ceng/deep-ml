import torch

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient (float)
        - direction: Unit vector (torch.Tensor) in direction of steepest ascent
        - descent_direction: Unit vector (torch.Tensor) in direction of steepest descent
    """
    # Your code here
    grad = torch.tensor(gradient)
    n = len(grad)
    magnitude = (torch.sum(grad**2))**(1/2)

    if magnitude == 0:
        return {'magnitude': magnitude, 'direction': torch.zeros(n),
        'descent_direction':torch.zeros(n) }

    direction = grad/magnitude 

    descent_direction = -1*direction

    return {'magnitude': magnitude, 'direction': direction, 'descent_direction': descent_direction}