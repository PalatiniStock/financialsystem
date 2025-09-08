import pandas as pd
import numpy as np
import networkx as nx
from .network_properties import compute_network_properties
from tqdm import tqdm

def run_node_perturbation_analysis(G: nx.Graph) -> pd.DataFrame:
    """
    Performs a node perturbation analysis to measure the robustness of a network.

    This function iteratively removes each node from the network, recalculates a
    suite of global network properties, and reports the change in those properties.
    The magnitude of the change is an indicator of the removed node's importance
    to the network's structural integrity.

    Args:
        G (nx.Graph): The original, unperturbed NetworkX Graph or DiGraph object.

    Returns:
        pd.DataFrame: A DataFrame where each row corresponds to a removed node
                      and columns represent the calculated properties of the
                      network *after* that node's removal.
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    # --- 1. Calculate properties of the original network as a baseline ---
    original_props = compute_network_properties(G)
    
    # Store results for each perturbation
    perturbation_results = []
    
    # --- 2. Iterate through each node, perturb the network, and recalculate ---
    # Using tqdm for a progress bar, as this can be a long process
    for node_to_remove in tqdm(G.nodes(), desc="Analyzing Node Perturbations"):
        # Create a copy of the graph to avoid modifying the original
        G_perturbed = G.copy()
        
        # Remove the current node
        G_perturbed.remove_node(node_to_remove)
        
        # --- 3. Calculate properties of the perturbed graph ---
        # We need a special function to handle potentially disconnected graphs
        perturbed_props = _calculate_robustness_properties(G_perturbed)
        
        # Add the name of the removed node for easy reference
        perturbed_props['removed_node'] = node_to_remove
        perturbation_results.append(perturbed_props)
        
    # --- 4. Compile and return the final report ---
    if not perturbation_results:
        return pd.DataFrame()
        
    report_df = pd.DataFrame(perturbation_results)
    report_df = report_df.set_index('removed_node')
    
    return report_df


def _calculate_robustness_properties(G: nx.Graph) -> dict:
    """
    A helper function to calculate properties relevant to network robustness,
    especially for graphs that may have become disconnected.
    """
    props = {}
    n = G.number_of_nodes()

    if n == 0:
        return {
            'num_connected_components': 0,
            'largest_component_size': 0,
            'global_efficiency': 0,
            'avg_path_length_in_lcc': np.nan
        }

    # --- Properties for potentially disconnected graphs ---
    if G.is_directed():
        connected_components = list(nx.weakly_connected_components(G))
    else:
        connected_components = list(nx.connected_components(G))
    
    props['num_connected_components'] = len(connected_components)
    
    if props['num_connected_components'] > 0:
        # Get the largest connected component (LCC)
        largest_component_nodes = max(connected_components, key=len)
        lcc_size = len(largest_component_nodes)
        props['largest_component_size'] = lcc_size
        
        # Create a subgraph of the LCC to calculate properties within it
        G_lcc = G.subgraph(largest_component_nodes)
        
        # Properties that are only meaningful for a connected component
        if lcc_size > 1:
            props['avg_path_length_in_lcc'] = nx.average_shortest_path_length(G_lcc)
        else:
            props['avg_path_length_in_lcc'] = np.nan
    else:
        props['largest_component_size'] = 0
        props['avg_path_length_in_lcc'] = np.nan

    # This property can be calculated on the full (potentially disconnected) graph
    props['global_efficiency'] = nx.global_efficiency(G)
    
    return props
