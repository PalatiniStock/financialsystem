import pandas as pd
import numpy as np
import networkx as nx
from typing import Union, Dict, Tuple, List
from itertools import product

def compute_multilink_matrix(
    layer_data: Union[pd.DataFrame, Dict[str, nx.Graph], np.ndarray],
    layer_order: List[str] = None
) -> Tuple[pd.DataFrame, Dict[int, str]]:
    """
    Computes a single matrix representing the multiplex structure of a network.

    Each cell [i, j] in the output matrix contains a unique integer ID representing
    the specific combination of layers (multilink) on which nodes i and j are connected.

    This function is flexible and accepts three types of layer-wise input:
    1. A pandas DataFrame with a 'layer' column.
    2. A dictionary of NetworkX graphs, where keys are layer names.
    3. A 3D NumPy array of shape (Layers, Nodes, Nodes).

    Args:
        layer_data (Union[pd.DataFrame, Dict, np.ndarray]): 
            The input data representing the network layers.
        layer_order (List[str], optional): 
            A list of layer names specifying the desired order for binary encoding.
            If None, the order is inferred (alphabetical for DataFrame/Dict).
            Crucial for consistent results when using Dict or DataFrame inputs.

    Returns:
        A tuple containing:
        - pd.DataFrame: The NxN multilink matrix.
        - Dict[int, str]: A mapping from each integer ID to its binary string representation.
    """
    # --- 1. Input Processing and Matrix Preparation ---
    adj_bin_dict = {}
    nodes_list = None
    
    if isinstance(layer_data, pd.DataFrame):
        if 'layer' not in layer_data.columns:
            raise ValueError("Input DataFrame is missing the required 'layer' column.")
        
        # Use provided layer_order or default to sorted
        layers = layer_order if layer_order else sorted(list(layer_data['layer'].unique()))
        
        # Get node list from the first layer to ensure consistency
        first_layer_df = layer_data[layer_data['layer'] == layers[0]].drop(columns=['layer'])
        nodes_list = first_layer_df.columns.tolist()

        for layer in layers:
            matrix_df = layer_data[layer_data['layer'] == layer].drop(columns=['layer'])
            # Reindex to ensure consistent node order across all layers
            adj_bin_dict[layer] = (matrix_df.reindex(index=nodes_list, columns=nodes_list) > 0).astype(int)

    elif isinstance(layer_data, dict):
        # --- THIS IS THE FIX ---
        # Respect the user-provided layer order or the dictionary's order.
        # Do NOT sort alphabetically unless no order is specified.
        layers = layer_order if layer_order else list(layer_data.keys())
        
        if not layers:
            raise ValueError("Input dictionary of graphs cannot be empty.")
        
        all_nodes = set()
        for graph in layer_data.values():
            all_nodes.update(graph.nodes())
        nodes_list = sorted(list(all_nodes))

        for layer in layers:
            graph = layer_data[layer]
            adj_matrix = nx.to_numpy_array(graph, nodelist=nodes_list, weight='weight')
            adj_bin_dict[layer] = (adj_matrix > 0).astype(int)
    
    elif isinstance(layer_data, np.ndarray):
        if layer_data.ndim != 3:
            raise ValueError("NumPy array input must be 3D (Layers, Nodes, Nodes).")
        if not layer_order or len(layer_order) != layer_data.shape[0]:
            raise ValueError("`layer_order` must be provided and match the number of layers in the NumPy array.")
        layers = layer_order
        nodes_list = [str(i) for i in range(layer_data.shape[1])]
        for i, layer in enumerate(layers):
            adj_bin_dict[layer] = (layer_data[i] > 0).astype(int)

    else:
        raise TypeError("Input must be a pandas DataFrame, a dictionary of graphs, or a 3D NumPy array.")

    # --- 2. Vectorized Multilink ID Calculation ---
    num_layers = len(layers)
    # The powers should be in descending order to match binary string representation
    powers_of_2 = 2 ** np.arange(num_layers - 1, -1, -1) 

    # Stack the binary matrices in the correct order
    stacked_matrices = np.stack([adj_bin_dict[layer] for layer in layers], axis=0)

    # Perform the vectorized dot product
    multilink_id_matrix = np.tensordot(stacked_matrices, powers_of_2, axes=([0], [0])).astype(int)

    # --- 3. Generate the Mapping ---
    multilink_map = {}
    binary_vectors = list(product([0, 1], repeat=num_layers))
    for vec in binary_vectors:
        binary_str = ''.join(map(str, vec))
        integer_id = int(binary_str, 2)
        multilink_map[integer_id] = binary_str
        
    # --- 4. Final DataFrame Assembly ---
    final_matrix_df = pd.DataFrame(multilink_id_matrix, index=nodes_list, columns=nodes_list)

    return final_matrix_df, multilink_map

