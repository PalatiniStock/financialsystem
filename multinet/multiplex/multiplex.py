import networkx as nx
import pandas as pd
import numpy as np
from itertools import product
from typing import Union, Dict
from multinet.network.network import build_threshold_network

def get_mlink_sorted(layer_corr_mat_df: pd.DataFrame) -> list:
    """Mock-up of your previously defined function."""
    if 'layer' not in layer_corr_mat_df.columns:
        raise ValueError("Input DataFrame is missing the required 'layer' column.")
    layers = list(layer_corr_mat_df['layer'].unique())
    num_layers = len(layers)
    binary_tuples = product([0, 1], repeat=num_layers)
    binary_strings = [''.join(map(str, bits)) for bits in binary_tuples]
    binary_strings.sort(key=lambda s: s.count('1'))
    return binary_strings



def compute_multiplex_optimized(layer_corr_mat_df: pd.DataFrame, threshold: float, weighted: bool = True) -> tuple:
    """
    Builds multiplex adjacency matrices for a given threshold in a vectorized way.

    Args:
        layer_corr_mat_df: DataFrame containing correlation matrices for each layer,
                           with a 'layer' column specifying the layer.
        threshold: The threshold to apply for creating the networks.
        weighted: If True, the resulting networks will be weighted.

    Returns:
        A tuple containing:
        - multiindex: The pandas MultiIndex for the multiplex matrices.
        - multi_adj: The binary multiplex adjacency DataFrame.
        - multi_adj_wt: The weighted multiplex adjacency DataFrame.
        - multidegree: A DataFrame with the degree for each node in each multilink.
    """
    # --- 1. Input Validation and Setup (largely unchanged, but streamlined) ---
    if 'layer' not in layer_corr_mat_df.columns:
        raise ValueError("Input DataFrame is missing the required 'layer' column.")
    
    temp_corr_df = layer_corr_mat_df.copy(deep=True)
    layers = list(temp_corr_df['layer'].unique())
    
    # Generate multilinks, excluding the '00...0' case
    mlink_list = get_mlink_sorted(temp_corr_df)
    if '0' * len(layers) in mlink_list:
        mlink_list.remove('0' * len(layers)) # Exclude the all-zero multilink

    # --- 2. Pre-computation and Matrix Validation ---
    adj_bin_dict = {}
    adj_wt_dict = {}
    nodes_list = None

    for layer in layers:
        corrmat = temp_corr_df[temp_corr_df['layer'] == layer].drop(columns=['layer'])
        
        if not corrmat.index.equals(corrmat.columns):
            raise ValueError(f"Correlation matrix for layer '{layer}' is not square.")

        if nodes_list is None:
            nodes_list = corrmat.columns.tolist() # Get node list from the first layer
        elif nodes_list != corrmat.columns.tolist():
            raise ValueError(f"Column/Index names for layer '{layer}' do not match the first layer.")
        
        # Build network and get adjacency matrices
        G = build_threshold_network(corrmat, threshold=threshold, weighted=weighted)
        # Ensure consistent node order
        adj_bin_dict[layer] = nx.to_numpy_array(G, nodelist=nodes_list, weight=None)
        adj_wt_dict[layer] = nx.to_numpy_array(G, nodelist=nodes_list, weight='weight')
        
    # --- 3. Vectorized Multiplex Matrix Construction ---
    num_nodes = len(nodes_list)
    multi_adj_matrices = []
    multi_adj_wt_matrices = []

    # Pre-calculate the inverted binary matrices
    inv_adj_bin_dict = {layer: 1 - adj for layer, adj in adj_bin_dict.items()}
    
    for mlink in mlink_list:
        # Initialize with an identity matrix for multiplication
        # The shape is (num_nodes, num_nodes)
        m_adj = np.ones((num_nodes, num_nodes))
        m_adj_wt = np.zeros((num_nodes, num_nodes))

        # This loop is fast as it only iterates over the number of layers (e.g., 3-4 times)
        for alpha, bit_char in enumerate(mlink):
            layer_name = layers[alpha]
            bit = int(bit_char)

            if bit == 1:
                m_adj *= adj_bin_dict[layer_name]
                m_adj_wt += adj_wt_dict[layer_name]
            else: # bit == 0
                m_adj *= inv_adj_bin_dict[layer_name]
                # The original formula uses the unweighted inverse for the weighted case
                m_adj_wt += inv_adj_bin_dict[layer_name]

        multi_adj_matrices.append(m_adj)
        multi_adj_wt_matrices.append(m_adj_wt)

    # --- 4. Final DataFrame Assembly ---
    multiindex = pd.MultiIndex.from_product([mlink_list, nodes_list], names=['multilink', 'node'])
    
    # Concatenate numpy arrays into a single large array and then create the DataFrame
    final_adj_array = np.vstack(multi_adj_matrices)
    final_adj_wt_array = np.vstack(multi_adj_wt_matrices)
    
    multi_adj = pd.DataFrame(final_adj_array, index=multiindex, columns=nodes_list)
    multi_adj_wt = pd.DataFrame(final_adj_wt_array, index=multiindex, columns=nodes_list)

    return multi_adj, multi_adj_wt

def create_multi_adjacency_matrices(
    layer_data: Union[pd.DataFrame, Dict[str, nx.Graph]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Decomposes layer-wise data into multilink-wise adjacency matrices.

    This function is flexible and accepts two types of input:
    1. A DataFrame containing multiple weighted adjacency matrices, identified
       by a 'layer' column.
    2. A dictionary where keys are layer names (str) and values are weighted
       NetworkX Graph objects.
       
    The weighted multi-adjacency matrix is calculated using a SUMMATIVE approach.

    Args:
        layer_data (Union[pd.DataFrame, Dict[str, nx.Graph]]): 
            The input data, either as a DataFrame or a dictionary of graphs.

    Returns:
        A tuple containing two DataFrames:
        - pd.DataFrame: The weighted multi-adjacency matrix (summative).
        - pd.DataFrame: The unweighted (binary) multi-adjacency matrix.
        Both are indexed with a MultiIndex ('multilink', 'node').
    """
    # --- 1. Input Processing and Matrix Preparation (Unchanged) ---
    adj_wt_dict = {}
    adj_bin_dict = {}
    inv_adj_bin_dict = {}
    nodes_list = None
    
    if isinstance(layer_data, pd.DataFrame):
        if 'layer' not in layer_data.columns:
            raise ValueError("Input DataFrame is missing the required 'layer' column.")
        layers = sorted(list(layer_data['layer'].unique()))
        for layer in layers:
            matrix_df = layer_data[layer_data['layer'] == layer].drop(columns=['layer'])
            if nodes_list is None:
                nodes_list = matrix_df.columns.tolist()
            adj_wt_dict[layer] = matrix_df.to_numpy()

    elif isinstance(layer_data, dict):
        layers = sorted(list(layer_data.keys()))
        all_nodes = set()
        for graph in layer_data.values():
            all_nodes.update(graph.nodes())
        nodes_list = sorted(list(all_nodes))
        for layer in layers:
            adj_wt_dict[layer] = nx.to_numpy_array(layer_data[layer], nodelist=nodes_list, weight='weight')
    
    else:
        raise TypeError("Input must be a pandas DataFrame or a dictionary of NetworkX graphs.")

    for layer in layers:
        adj_bin_dict[layer] = (adj_wt_dict[layer] > 0).astype(int)
        inv_adj_bin_dict[layer] = 1 - adj_bin_dict[layer]

    # --- 2. MODIFIED Vectorized Multiplex Matrix Construction ---
    num_nodes = len(nodes_list)
    multi_adj_matrices = []
    multi_adj_wt_matrices = []
    mlink_vectors = list(product([0, 1], repeat=len(layers)))[1:]

    for mlink_vector in mlink_vectors:
        # --- Unweighted matrix calculation (multiplicative, unchanged) ---
        # This correctly determines the EXISTENCE of the multilink
        m_adj = np.ones((num_nodes, num_nodes))
        for i, bit in enumerate(mlink_vector):
            layer_name = layers[i]
            if bit == 1:
                m_adj *= adj_bin_dict[layer_name]
            else:
                m_adj *= inv_adj_bin_dict[layer_name]
        
        # --- MODIFIED Weighted matrix calculation (summative) ---
        # Start with a matrix of zeros
        m_adj_wt_sum = np.zeros((num_nodes, num_nodes))
        for i, bit in enumerate(mlink_vector):
            if bit == 1: # If the layer is part of the multilink...
                layer_name = layers[i]
                # ...add its weights to the sum.
                m_adj_wt_sum += adj_wt_dict[layer_name]
        
        # The final weighted matrix is the sum of weights ONLY where the
        # multilink actually exists.
        m_adj_wt = m_adj * m_adj_wt_sum
        
        multi_adj_matrices.append(m_adj)
        multi_adj_wt_matrices.append(m_adj_wt)

    # --- 3. Final DataFrame Assembly (Unchanged) ---
    mlink_list_str = [''.join(map(str, vec)) for vec in mlink_vectors]
    multiindex = pd.MultiIndex.from_product([mlink_list_str, nodes_list], names=['multilink', 'node'])
    
    final_adj_array = np.vstack(multi_adj_matrices)
    final_adj_wt_array = np.vstack(multi_adj_wt_matrices)
    
    multi_adj = pd.DataFrame(final_adj_array, index=multiindex, columns=nodes_list)
    multi_adj_wt = pd.DataFrame(final_adj_wt_array, index=multiindex, columns=nodes_list)

    return multi_adj_wt, multi_adj

def get_graph_for_multilink(
    multi_adj_df: pd.DataFrame, 
    multilink_id: str, 
    weighted: bool = True
) -> nx.Graph:
    """
    Extracts a single NetworkX graph for a specific multilink from a multi-adjacency matrix.

    Args:
        multi_adj_df (pd.DataFrame): 
            The weighted or unweighted multi-adjacency DataFrame with a 
            MultiIndex ('multilink', 'node').
        multilink_id (str): 
            The binary string ID of the multilink to extract (e.g., '100', '011').
        weighted (bool): 
            If True (default), the graph edges will have a 'weight' attribute.

    Returns:
        nx.Graph: A NetworkX graph representing the network for the specified multilink.
    """
    try:
        # Select the adjacency matrix for the specific multilink
        adj_matrix = multi_adj_df.loc[multilink_id]
        
        # Create the graph
        G = nx.from_pandas_adjacency(adj_matrix)
        
        if not weighted:
            # If the user wants an unweighted graph, remove the weight attribute
            for _, _, d in G.edges(data=True):
                if 'weight' in d:
                    d.pop('weight')
        else:
            # Clean up zero-weight edges that might exist from the matrix
             zero_weight_edges = [
                (u, v) for u, v, d in G.edges(data=True) if d.get('weight', 1.0) == 0
            ]
             G.remove_edges_from(zero_weight_edges)

        return G

    except KeyError:
        raise KeyError(f"Multilink ID '{multilink_id}' not found in the DataFrame index.")
