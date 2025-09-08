import numpy as np
import networkx as nx
import pandas as pd
from statistics import mean

def compute_network_properties(G: nx.Graph, network_name: str = 'network') -> pd.DataFrame:
    """
    Calculates a suite of global properties for a graph, automatically adapting
    to whether the graph is directed or undirected.

    Args:
        G: A NetworkX Graph or DiGraph object.
        network_name: An identifier for the network, used as the index for the DataFrame.

    Returns:
        A single-row pandas DataFrame containing the calculated network properties.
    """
    n = G.number_of_nodes()
    
    # --- Universal Properties (for both graph types) ---
    props = {
        'nodes': n,
        'edges': G.number_of_edges(),
        'is_directed': G.is_directed()
    }

    if n > 0:
        props['avg_degree'] = sum(d for _, d in G.degree()) / n
        props['global_efficiency'] = nx.global_efficiency(G)

    # --- Undirected-Specific Properties ---
    if not G.is_directed():
        props['avg_clustering'] = nx.average_clustering(G) if n > 0 else 0
        try:
            if nx.is_connected(G):
                props['diameter'] = nx.diameter(G)
                props['radius'] = nx.radius(G)
                props['avg_path_length'] = nx.average_shortest_path_length(G)
            else:
                 props.update({'diameter': np.nan, 'radius': np.nan, 'avg_path_length': np.nan})
        except nx.NetworkXError:
            props.update({'diameter': np.nan, 'radius': np.nan, 'avg_path_length': np.nan})

    # --- Directed-Specific Properties ---
    elif G.is_directed():
        props['reciprocity'] = nx.reciprocity(G) if n > 0 else 0
        props['transitivity'] = nx.transitivity(G) if n > 0 else 0
        props['is_strongly_connected'] = nx.is_strongly_connected(G) if n > 0 else False
        props['is_weakly_connected'] = nx.is_weakly_connected(G) if n > 0 else False

    # Return as a single-row DataFrame
    return pd.DataFrame([props], index=[network_name])
