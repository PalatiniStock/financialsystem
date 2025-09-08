import numpy as np

def multilink_vector_to_int(vector: np.ndarray) -> int:
    """
    Converts a binary multilink vector to its integer representation.
    
    Example: [1, 0, 1] -> 5
    
    Args:
        vector (np.ndarray): A 1D array of 0s and 1s.

    Returns:
        int: The unique integer ID for that multilink vector.
    """
    # Create powers of 2 (e.g., [1, 2, 4, 8...])
    powers = 2 ** np.arange(len(vector))
    # Perform a dot product to get the integer value
    return vector.dot(powers)