import networkx as nx
import pandas as pd
import numpy as np

def compute_node_properties(G: nx.Graph) -> pd.DataFrame:
    """
    Computes node-level properties, automatically adapting to the graph type.
    ... (docstring is unchanged) ...
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    try:
        pagerank_scores = nx.pagerank(G)
    except nx.PowerIterationFailedConvergence:
        pagerank_scores = {n: np.nan for n in G.nodes()}

    props = {
        'betweenness_centrality': nx.betweenness_centrality(G),
        'closeness_centrality': nx.closeness_centrality(G),
        'pagerank': pagerank_scores
    }

    if not G.is_directed():
        props['degree_centrality'] = nx.degree_centrality(G)
        props['clustering_coefficient'] = nx.clustering(G)
    elif G.is_directed():
        props['in_degree_centrality'] = nx.in_degree_centrality(G)
        props['out_degree_centrality'] = nx.out_degree_centrality(G)
        try:
            hubs, authorities = nx.hits(G, max_iter=500)
            props['hub_score'] = hubs
            props['authority_score'] = authorities
        except nx.PowerIterationFailedConvergence:
            props['hub_score'] = {n: np.nan for n in G.nodes()}
            props['authority_score'] = {n: np.nan for n in G.nodes()}
            
    df = pd.DataFrame(props)
    
    # --- NEW INTEGRATION ---
    # Compute core/periphery properties and merge them into the main DataFrame
    core_props_df = compute_core_periphery_properties(G)
    df = df.merge(core_props_df, left_index=True, right_index=True, how='left')
    
    df.index.name = 'node'
    return df

# --- NEW FUNCTION ---
def compute_core_periphery_properties(G: nx.Graph) -> pd.DataFrame:
    """
    Computes core-periphery properties for each node using K-Core Decomposition.

    Args:
        G (nx.Graph): A NetworkX Graph object.

    Returns:
        pd.DataFrame: A DataFrame with the k-core number for each node and a
                      boolean flag identifying if the node is in the main core.
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame(columns=['k_core_number', 'is_core'])

    # NetworkX's core_number function returns a dictionary {node: k-core number}
    core_numbers = nx.core_number(G)
    
    if not core_numbers: # Handle empty graph case
        return pd.DataFrame(columns=['k_core_number', 'is_core'])
        
    # Find the maximum k-core number in the network, which defines the main core
    max_k_core = max(core_numbers.values())
    
    # Create a DataFrame from the dictionary
    df = pd.DataFrame.from_dict(core_numbers, orient='index', columns=['k_core_number'])
    
    # Add a boolean column to easily identify core nodes
    df['is_core'] = df['k_core_number'] == max_k_core
    
    return df

