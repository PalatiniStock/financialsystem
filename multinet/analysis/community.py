import networkx as nx
import pandas as pd
from typing import Dict

def detect_communities(G: nx.Graph) -> Dict[object, int]:
    """
    Detects communities in a graph using the Louvain method.

    This function is suitable for undirected graphs. It partitions the nodes
    into communities that are densely connected internally.

    Args:
        G (nx.Graph): An undirected NetworkX Graph object.

    Returns:
        Dict[object, int]: A dictionary mapping each node to an integer
                           community ID. Nodes in the same community will have
                           the same ID.
    """
    if G.is_directed() or G.number_of_nodes() == 0:
        return {}

    # The Louvain algorithm returns a list of sets, where each set is a community
    communities = nx.community.louvain_communities(G, seed=42)
    
    # Convert the list of sets to a more usable node -> community_id dictionary
    node_community_map = {}
    for i, community_set in enumerate(communities):
        for node in community_set:
            node_community_map[node] = i
            
    return node_community_map
