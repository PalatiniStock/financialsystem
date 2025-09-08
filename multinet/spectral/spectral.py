import numpy as np
import networkx as nx
import pandas as pd
from scipy.stats import entropy

def compute_laplacian_matrix(adj_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs the Laplacian matrix from an adjacency matrix.
    ... (code for this function is unchanged) ...
    """
    if not adj_matrix.index.equals(adj_matrix.columns):
        raise ValueError("Adjacency matrix must be square.")
        
    A = adj_matrix.values
    degrees = np.sum(A, axis=1)
    D = np.diag(degrees)
    L = D - A
    
    return pd.DataFrame(L, index=adj_matrix.index, columns=adj_matrix.columns)


def compute_spectral_entropy(G: nx.Graph, tolerance: float = 1e-10) -> float:
    """
    Calculates the spectral entropy of a graph from its normalized Laplacian matrix.
    ... (docstring is unchanged) ...
    """
    # --- THIS IS THE FIX for the RuntimeWarning ---
    # Add a check to handle trivial graphs that can cause numerical issues.
    if G.number_of_nodes() < 2:
        return np.nan # Entropy is undefined for single-node or empty graphs

    # 1. Get the normalized Laplacian matrix
    L_norm = nx.normalized_laplacian_matrix(G)
    
    # 2. Calculate its eigenvalues, handling potential convergence errors
    try:
        eigenvalues = np.linalg.eigvalsh(L_norm.toarray())
    except np.linalg.LinAlgError:
        return np.nan
    
    # 3. Set near-zero eigenvalues to zero
    eigenvalues[np.abs(eigenvalues) < tolerance] = 0.0
    
    # 4. Normalize the eigenvalues
    eigen_sum = np.sum(np.abs(eigenvalues))
    if eigen_sum == 0:
        return 0.0 
        
    norm_eigenvalues = np.abs(eigenvalues) / eigen_sum
    
    # 5. Calculate entropy
    return entropy(norm_eigenvalues[norm_eigenvalues > 0], base=2)


def compute_spectral_properties(G: nx.Graph) -> dict:
    """
    Performs spectral analysis on a graph's Laplacian matrix.
    ... (code for this function is unchanged) ...
    """
    # --- THIS IS THE FIX for the RuntimeWarning ---
    # Add a check for trivial graphs
    if G.number_of_nodes() < 2:
        return {
            'eigenvalues': np.array([]),
            'eigenvectors': np.array([]),
            'algebraic_connectivity': np.nan
        }

    L = nx.normalized_laplacian_matrix(G)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(L.toarray())
    except np.linalg.LinAlgError:
         return {
            'eigenvalues': np.array([]),
            'eigenvectors': np.array([]),
            'algebraic_connectivity': np.nan
        }

    sorted_idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sorted_idx]
    eigenvectors = eigenvectors[:, sorted_idx]
    
    algebraic_connectivity = eigenvalues[1] if len(eigenvalues) > 1 else np.nan

    return {
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'algebraic_connectivity': algebraic_connectivity
    }


def compute_principal_component_analysis(matrix: pd.DataFrame) -> dict:
    """
    Performs Principal Component Analysis (PCA) on a correlation or covariance matrix.
    ... (code for this function is unchanged) ...
    """
    if not matrix.index.equals(matrix.columns):
        raise ValueError("Input matrix must be square.")
        
    eigenvalues, eigenvectors = np.linalg.eigh(matrix.values)
    
    sorted_idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_idx]
    eigenvectors = eigenvectors[:, sorted_idx]
    
    explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
    
    return {
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'explained_variance_ratio': explained_variance_ratio
    }

