import networkx as nx
import pandas as pd
import itertools

def add_sector_attributes(G: nx.Graph, sector_mapping: dict) -> nx.Graph:
    """
    Adds a 'sector' attribute to each node in a graph.

    This function is used to prepare a graph for sector-level analysis by
    assigning a sector category to each node.

    Args:
        G (nx.Graph): The NetworkX graph to which attributes will be added.
                      The function modifies the graph in place.
        sector_mapping (dict): A dictionary where keys are node names and
                               values are their corresponding sector names (str).

    Returns:
        nx.Graph: The same graph object with 'sector' attributes added to its nodes.
    """
    nx.set_node_attributes(G, sector_mapping, name='sector')
    return G

def calculate_sector_connectivity(G: nx.Graph, normalize: bool = True) -> pd.DataFrame:
    """
    Calculates the connectivity matrix between all sectors in a graph.

    This function computes a matrix where each cell [i, j] represents the
    total weighted connectivity between sector i and sector j. The diagonal
    elements represent the internal (intra-sector) connectivity.

    Args:
        G (nx.Graph): A NetworkX graph where nodes must have a 'sector' attribute.
        normalize (bool): If True (default), normalizes the connectivity to produce
                        a density value (0 to 1). If False, returns the raw sum
                        of edge weights.

    Returns:
        pd.DataFrame: An S x S matrix (where S is the number of sectors)
                      detailing the connectivity between each pair of sectors.
    """
    # 1. Check for sector attributes and get unique sectors
    if not any('sector' in data for _, data in G.nodes(data=True)):
        raise ValueError("Nodes in the graph do not have a 'sector' attribute. "
                         "Use add_sector_attributes() first.")
    
    sectors = sorted(pd.Series(nx.get_node_attributes(G, 'sector')).unique())
    sector_nodes = {s: [n for n, d in G.nodes(data=True) if d['sector'] == s] for s in sectors}
    
    # 2. Initialize the connectivity matrix
    connectivity_matrix = pd.DataFrame(0.0, index=sectors, columns=sectors)

    # 3. Calculate the sum of weights between sectors
    for u, v, data in G.edges(data=True):
        sector_u = G.nodes[u]['sector']
        sector_v = G.nodes[v]['sector']
        weight = data.get('weight', 1.0) # Default to 1.0 for unweighted graphs
        
        # --- THIS IS THE FIX ---
        # For an undirected graph, an edge (u, v) contributes to the
        # connectivity matrix symmetrically in all cases.
        connectivity_matrix.loc[sector_u, sector_v] += weight
        if sector_u != sector_v:
            connectivity_matrix.loc[sector_v, sector_u] += weight
        # If it's an intra-sector link (u and v in the same sector),
        # the single edge contributes to the total internal weight, which
        # should be symmetric. We handle this by doubling the diagonal later.
        
    # Correct the diagonal for undirected graphs
    for sector in sectors:
        connectivity_matrix.loc[sector, sector] *= 2


    if not normalize:
        return connectivity_matrix

    # 4. Normalize the matrix to get density (connectedness)
    density_matrix = connectivity_matrix.copy()
    for s1, s2 in itertools.product(sectors, repeat=2):
        n1 = len(sector_nodes[s1])
        n2 = len(sector_nodes[s2])
        
        if s1 == s2:
            # Max possible internal connections for an undirected graph
            max_links = n1 * (n1 - 1)
        else:
            # Max possible external connections
            max_links = n1 * n2
        
        if max_links > 0:
            density_matrix.loc[s1, s2] = connectivity_matrix.loc[s1, s2] / max_links
        else:
            density_matrix.loc[s1, s2] = 0.0
            
    return density_matrix

