import numpy as np
import networkx as nx
import pandas as pd
from typing import Tuple, Dict

def generate_sample_network_data(
    threshold: float = 0.75
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, nx.Graph]]:
    """
    Generates consistent, fully deterministic sample multi-layer network data for testing.
    This version uses a fixed base matrix to ensure tests are 100% repeatable.
    """
    # --- 1. Define the network structure ---
    nodes = ['CU', 'MU', 'KU', 'TU', 'CMU', 'KKU', 'PSU']
    layers = ['Research', 'Social', 'Funding']
    
    # --- Use a fixed, non-random base matrix for deterministic tests ---
    base_matrix = np.array([
        [1.0, 0.2, 0.3, 0.1, 0.4, 0.2, 0.1],
        [0.2, 1.0, 0.1, 0.2, 0.3, 0.1, 0.2],
        [0.3, 0.1, 1.0, 0.4, 0.1, 0.2, 0.3],
        [0.1, 0.2, 0.4, 1.0, 0.2, 0.1, 0.2],
        [0.4, 0.3, 0.1, 0.2, 1.0, 0.3, 0.1],
        [0.2, 0.1, 0.2, 0.1, 0.3, 1.0, 0.4],
        [0.1, 0.2, 0.3, 0.2, 0.1, 0.4, 1.0],
    ])
    
    # --- 2. Initialize storage ---
    all_corr_dfs = []
    all_adj_dfs = []
    layer_graphs = {}

    # --- 3. Generate data for each layer ---
    for layer in layers:
        corr_matrix = base_matrix.copy()
        
        # Inject specific high-correlation patterns
        if layer == 'Research':
            corr_matrix[0, 1] = 0.95; corr_matrix[1, 0] = 0.95  # CU-MU
            corr_matrix[0, 4] = 0.85; corr_matrix[4, 0] = 0.85  # CU-CMU
        elif layer == 'Social':
            corr_matrix[2, 3] = 0.90; corr_matrix[3, 2] = 0.90  # KU-TU
            corr_matrix[5, 6] = 0.88; corr_matrix[6, 5] = 0.88  # KKU-PSU
        elif layer == 'Funding':
            corr_matrix[0, 2] = 0.82; corr_matrix[2, 0] = 0.82  # CU-KU
            corr_matrix[0, 5] = 0.78; corr_matrix[5, 0] = 0.78  # CU-KKU
        
        # Create DataFrames
        corr_df_layer = pd.DataFrame(corr_matrix, index=nodes, columns=nodes)
        corr_df_layer['layer'] = layer
        all_corr_dfs.append(corr_df_layer)
        
        adj_matrix_layer = corr_df_layer.drop(columns='layer').copy()
        adj_matrix_layer[abs(adj_matrix_layer) < threshold] = 0
        adj_matrix_layer['layer'] = layer
        all_adj_dfs.append(adj_matrix_layer)

        # Create NetworkX Graph
        G = nx.from_pandas_adjacency(adj_matrix_layer.drop(columns=['layer']))
        G.remove_edges_from(list(nx.selfloop_edges(G)))
        layer_graphs[layer] = G
        
    # --- 4. Concatenate and return final outputs (CORRECTED) ---
    # The concat operation correctly creates the long-form DataFrame with a node index.
    # No reset_index() is needed.
    final_corr_df = pd.concat(all_corr_dfs)
    final_adj_df = pd.concat(all_adj_dfs)
    
    return final_corr_df, final_adj_df, layer_graphs

