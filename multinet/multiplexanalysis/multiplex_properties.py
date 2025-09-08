import pandas as pd
import numpy as np

def calculate_average_overlapping_degree(multi_adj: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the average overlapping degree using the unweighted adjacency matrix.

    This metric provides a single value that represents the overall edge overlap
    across all layers, normalized by the total number of nodes and layers.

    Args:
        multi_adj: The binary (unweighted) multiplex adjacency DataFrame.

    Returns:
        A single-row DataFrame with the calculated average overlapping degree.
    """
    # Get the multilink index from the DataFrame
    multilinks = multi_adj.index.get_level_values('multilink').unique()
    num_layers = len(multilinks[0])
    num_nodes = len(multi_adj.index.get_level_values('node').unique())

    # Calculate the sum of degrees for each multilink
    multidegree_sum = multi_adj.groupby(level='multilink').sum().sum(axis=1)

    # Calculate the contribution of each multilink to the overlap
    overlap_sum = 0
    for multilink, total_degree in multidegree_sum.items():
        # The number of '1's in the multilink string is the number of overlapping layers
        num_ones = multilink.count('1')
        if num_ones > 1:
            overlap_sum += (num_ones - 1) * total_degree

    # Normalize the result
    denominator = (num_layers - 1) * num_nodes * (num_nodes - 1)
    if denominator == 0:
        avg_overlap = 0
    else:
        avg_overlap = overlap_sum / denominator
    
    return pd.DataFrame([{'average_overlapping_degree': avg_overlap}])


def calculate_multilink_uniqueness(multi_adj: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the uniqueness of each multilink using the unweighted adjacency matrix.

    Uniqueness is defined as the fraction of all edges in the multiplex that
    exist *only* in that specific multilink configuration.

    Args:
        multi_adj: The binary (unweighted) multiplex adjacency DataFrame.

    Returns:
        A DataFrame with the uniqueness ratio for each multilink.
    """
    # Total number of edges in the entire multiplex system (counting each edge pair once)
    total_edges = multi_adj.sum().sum() / 2
    
    if total_edges == 0:
        return pd.DataFrame({'uniqueness_ratio': 0}, index=multi_adj.index.get_level_values('multilink').unique())

    # Number of edges specific to each multilink
    multilink_edges = multi_adj.groupby(level='multilink').sum().sum(axis=1) / 2
    
    # Uniqueness is the ratio of edges in a multilink to the total edges
    uniqueness_ratio = multilink_edges / total_edges
    
    return pd.DataFrame(uniqueness_ratio, columns=['uniqueness_ratio'])