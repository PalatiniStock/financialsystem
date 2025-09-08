import pandas as pd
import numpy as np

def compute_multidegree(multi_adj: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the degree of each node for each multilink using the unweighted adjacency matrix.

    The degree of a node in a specific multilink is the number of other nodes
    it is connected to in that exact configuration of layers.

    Args:
        multi_adj: The binary (unweighted) multiplex adjacency DataFrame, with a MultiIndex
                   of ('multilink', 'node').

    Returns:
        A DataFrame where rows are multilinks and columns are nodes, containing
        the degree of each node in each multilink.
    """
    # The multidegree is the sum of connections for each node within each multilink group
    multidegree = multi_adj.groupby(level='multilink').sum()
    return multidegree


def compute_multistrength(multi_adj_wt: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the strength of each node for each multilink using the weighted adjacency matrix.

    The strength is the sum of the weights of the connections for a node in a
    specific multilink configuration.

    Args:
        multi_adj_wt: The weighted multiplex adjacency DataFrame, with a MultiIndex
                      of ('multilink', 'node').

    Returns:
        A DataFrame where rows are multilinks and columns are nodes, containing
        the strength of each node in each multilink.
    """
    # The multistrength is the sum of weighted connections for each node
    multistrength = multi_adj_wt.groupby(level='multilink').sum()
    return multistrength