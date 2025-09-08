import pandas as pd
import numpy as np
import networkx as nx

def calculate_rmt_eigenvalue_bounds(n_rows: int, n_cols: int, var: float = 1.0) -> tuple[float, float]:
    """
    Calculates the theoretical minimum and maximum eigenvalue bounds for a random
    correlation matrix (Wishart matrix) based on the Marchenko-Pastur law.

    Args:
        n_rows: The number of rows (e.g., time points) in the original time-series data.
        n_cols: The number of columns (e.g., variables) in the original time-series data.
        var: The variance of the random variables, which is 1.0 for a correlation matrix.

    Returns:
        A tuple containing the theoretical minimum (lambda_min) and maximum (lambda_max)
        eigenvalues for a random matrix of the given dimensions.
    """
    q = n_rows / n_cols
    lambda_max = var * (1.0 + 1.0/q + 2.0 * np.sqrt(1.0/q))
    lambda_min = var * (1.0 + 1.0/q - 2.0 * np.sqrt(1.0/q))
    return lambda_min, lambda_max


def generate_shuffled_correlation_matrix(time_series_df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a null model correlation matrix by shuffling each column of the
    original time-series data independently. This process destroys the temporal
    correlations while preserving the distribution of values within each variable.

    Args:
        time_series_df: A pandas DataFrame where rows are observations (time) and
                        columns are variables.

    Returns:
        A pandas DataFrame representing the correlation matrix of the shuffled data.
    """
    shuffled_df = time_series_df.copy()
    for col in shuffled_df.columns:
        np.random.shuffle(shuffled_df[col].values)
    
    return shuffled_df.corr()


def generate_wishart_correlation_matrix(n_rows: int, n_cols: int) -> pd.DataFrame:
    """
    Creates a null model correlation matrix from a purely random Wishart matrix.
    This simulates a correlation matrix derived from a system with no underlying
    correlations.

    Args:
        n_rows: The number of rows (time points) for the simulated random data.
        n_cols: The number of columns (variables) for the simulated random data.

    Returns:
        A pandas DataFrame representing the random correlation matrix.
    """
    # Generate a random matrix from a standard normal distribution
    random_matrix = np.random.randn(n_rows, n_cols)
    
    # Create a DataFrame for easy correlation calculation
    random_df = pd.DataFrame(random_matrix, columns=[f'V{i+1}' for i in range(n_cols)])
    
    return random_df.corr()


def analyze_correlation_with_rmt(corr_matrix: pd.DataFrame, n_rows: int) -> dict:
    """
    Performs a Random Matrix Theory (RMT) analysis on a given correlation matrix.

    It computes the eigenvalues of the empirical correlation matrix and compares them
    against the theoretical bounds of a random Wishart matrix. Eigenvalues outside
    these bounds are considered to represent non-random, genuine correlations.

    Args:
        corr_matrix: The empirical correlation matrix (pandas DataFrame).
        n_rows: The number of rows (e.g., time points) used to generate the
                correlation matrix.

    Returns:
        A dictionary containing the RMT analysis results:
        - 'eigenvalues': The eigenvalues of the empirical correlation matrix, sorted.
        - 'rmt_bounds': A tuple (min, max) of the theoretical eigenvalue bounds.
        - 'n_significant_eigenvalues': The number of eigenvalues that fall outside
          the theoretical bounds.
    """
    if not corr_matrix.index.equals(corr_matrix.columns):
        raise ValueError("Correlation matrix must be square.")
        
    n_cols = corr_matrix.shape[1]
    
    # 1. Calculate the theoretical eigenvalue bounds
    lambda_min, lambda_max = calculate_rmt_eigenvalue_bounds(n_rows, n_cols)
    
    # 2. Calculate the eigenvalues of the empirical correlation matrix
    eigenvalues = np.linalg.eigvalsh(corr_matrix.values)
    eigenvalues.sort()
    
    # 3. Identify eigenvalues that fall outside the random bounds
    significant_eigenvalues = [
        eig for eig in eigenvalues if not (lambda_min <= eig <= lambda_max)
    ]
    
    return {
        'eigenvalues': eigenvalues,
        'rmt_bounds': (lambda_min, lambda_max),
        'n_significant_eigenvalues': len(significant_eigenvalues),
        'significant_eigenvalues': significant_eigenvalues
    }