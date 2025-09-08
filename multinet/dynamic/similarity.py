import networkx as nx

def calculate_jaccard_similarity(G1: nx.Graph, G2: nx.Graph) -> float:
    """
    Calculates the Jaccard similarity between the edge sets of two graphs.

    The Jaccard similarity is defined as the size of the intersection of the
    edge sets divided by the size of their union. It measures the fraction of
    edges that are shared between the two networks. The value is between 0 and 1.

    Args:
        G1 (nx.Graph): The first network.
        G2 (nx.Graph): The second network.

    Returns:
        float: The Jaccard similarity coefficient.
    """
    edges1 = set(G1.edges())
    edges2 = set(G2.edges())
    
    intersection_size = len(edges1.intersection(edges2))
    union_size = len(edges1.union(edges2))
    
    if union_size == 0:
        return 1.0  # Two empty graphs are perfectly similar
        
    return intersection_size / union_size
