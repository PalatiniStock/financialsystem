import pandas as pd
import networkx as nx
from typing import Dict, Tuple
import multinet as mnx
from tqdm import tqdm

def compare_network_analyses(
    networks: Dict[str, nx.Graph]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analyzes and compares properties across a collection of single-layer networks.

    This function takes a dictionary of NetworkX graphs, runs a full analysis
    on each one, and aggregates the results into two summary DataFrames for
    easy comparison.

    Args:
        networks (Dict[str, nx.Graph]): A dictionary where keys are unique names
                                      for the networks (e.g., 'Empirical', 'Null Model A')
                                      and values are the NetworkX Graph objects.

    Returns:
        A tuple containing two pandas DataFrames:
        - pd.DataFrame: A summary of global network properties, where each row
                        corresponds to one of the input networks.
        - pd.DataFrame: A long-form DataFrame of all node properties, with a
                        MultiIndex ('network_name', 'node') for easy grouping
                        and comparison.
    """
    if not networks:
        raise ValueError("Input dictionary of networks cannot be empty.")

    all_network_props = []
    all_node_props = []

    # Iterate through the dictionary of networks with a progress bar
    for network_name, G in tqdm(networks.items(), desc="Analyzing Networks"):
        # Use the powerful SystemAnalyzer you've already built
        analyzer = mnx.NetworkAnalyzer(G)
        
        # --- Network-level properties ---
        # The function already returns a DataFrame indexed by network name,
        # so we'll just update the index to match our input name.
        net_props = analyzer.get_network_properties()
        net_props.index = [network_name]
        all_network_props.append(net_props)
        
        # --- Node-level properties ---
        node_props = analyzer.get_node_properties()
        all_node_props.append(node_props)

    # --- Aggregate the results into final DataFrames ---
    
    # Combine all single-row network property DataFrames into one table
    summary_network_df = pd.concat(all_network_props)
    
    # Combine all node property DataFrames, using the network names as keys
    # to create a useful MultiIndex for comparison.
    summary_node_df = pd.concat(all_node_props, keys=networks.keys(), names=['network_name', 'node'])

    return summary_network_df, summary_node_df
