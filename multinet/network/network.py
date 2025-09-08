import networkx as nx
import pandas as pd

# --- Undirected Graph Builders ---

def build_graph_from_adjacency(adj_matrix: pd.DataFrame) -> nx.Graph:
    """
    Creates a weighted, undirected graph from an adjacency matrix.

    The adjacency matrix should be symmetric for an undirected graph. The values
    in the matrix are used as the 'weight' attribute for the edges.

    Args:
        adj_matrix: A pandas DataFrame where the index and columns represent nodes.

    Returns:
        A NetworkX Graph object.
    """
    if not adj_matrix.index.equals(adj_matrix.columns):
        raise ValueError("Adjacency matrix must be square (index and columns must match).")
        
    G = nx.from_pandas_adjacency(adj_matrix, create_using=nx.Graph)
    return G


def build_graph_from_edgelist(
    edgelist: pd.DataFrame,
    source_col: str = 'source',
    target_col: str = 'target',
    weight_col: str = None
) -> nx.Graph:
    """
    Creates an undirected graph from an edge list DataFrame.

    Each row in the DataFrame represents an edge between the source and target nodes.

    Args:
        edgelist: A pandas DataFrame containing the edge list.
        source_col: The name of the column for source nodes.
        target_col: The name of the column for target nodes.
        weight_col: The name of the column for edge weights. If None, the
                    edges will be unweighted.

    Returns:
        A NetworkX Graph object.
    """
    required_cols = [source_col, target_col]
    if weight_col:
        required_cols.append(weight_col)
        
    if not all(col in edgelist.columns for col in required_cols):
        raise ValueError(f"Edgelist DataFrame must contain the columns: {required_cols}")

    G = nx.from_pandas_edgelist(
        edgelist,
        source=source_col,
        target=target_col,
        edge_attr=weight_col,
        create_using=nx.Graph  # Use nx.Graph for undirected
    )
    return G


def build_threshold_network(corrmat: pd.DataFrame, threshold: float, weighted: bool = True) -> nx.Graph:
    """
    Builds an undirected network from a correlation matrix based on a threshold.
    Args:
        corrmat: A DataFrame representing the correlation matrix.
        threshold: The absolute correlation threshold for including edges.
        weighted: If True, the edges are weighted by the correlation value.
    Returns:
        A NetworkX Graph object.
    """
    G = nx.Graph()
    G.add_nodes_from(corrmat.columns)
    for i in range(len(corrmat.columns)):
        for j in range(i + 1, len(corrmat.columns)):
            if abs(corrmat.iloc[i, j]) >= threshold:
                weight = corrmat.iloc[i, j] if weighted else 1
                G.add_edge(corrmat.columns[i], corrmat.columns[j], weight=weight)
    return G


def build_mst_network(corrmat: pd.DataFrame) -> nx.Graph:
    """
    Builds a Minimum Spanning Tree (MST) network from a correlation matrix.
    Args:
        corrmat: A DataFrame representing the correlation matrix.
    Returns:
        A NetworkX Graph object representing the MST.
    """
    G = nx.from_pandas_adjacency(-corrmat)
    mst = nx.minimum_spanning_tree(G)
    return mst

# --- Directed Graph (DiGraph) Builders ---

def build_digraph_from_adjacency(adj_matrix: pd.DataFrame) -> nx.DiGraph:
    """
    Creates a directed graph (DiGraph) from an adjacency matrix.
    Args:
        adj_matrix: A pandas DataFrame where the index and columns represent nodes.
    Returns:
        A NetworkX DiGraph object.
    """
    if not adj_matrix.index.equals(adj_matrix.columns):
        raise ValueError("Adjacency matrix must be square (index and columns must match).")
    G = nx.from_pandas_adjacency(adj_matrix, create_using=nx.DiGraph)
    return G


def build_digraph_from_edgelist(
    edgelist: pd.DataFrame,
    source_col: str = 'source',
    target_col: str = 'target',
    weight_col: str = None
) -> nx.DiGraph:
    """
    Creates a directed graph (DiGraph) from an edge list DataFrame.
    Args:
        edgelist: A pandas DataFrame containing the edge list.
        source_col: The name of the column for source nodes.
        target_col: The name of the column for target nodes.
        weight_col: The name of the column for edge weights. If None, edges are unweighted.
    Returns:
        A NetworkX DiGraph object.
    """
    required_cols = [source_col, target_col]
    if weight_col:
        required_cols.append(weight_col)
    if not all(col in edgelist.columns for col in required_cols):
        raise ValueError(f"Edgelist DataFrame must contain the columns: {required_cols}")
    G = nx.from_pandas_edgelist(
        edgelist,
        source=source_col,
        target=target_col,
        edge_attr=weight_col,
        create_using=nx.DiGraph
    )
    return G

# --- Graph Conversion ---

def convert_to_unweighted(G: nx.Graph) -> nx.Graph:
    """
    Converts a weighted graph to an unweighted graph.

    This function creates a new graph of the same type (Graph or DiGraph) with
    the same nodes and edges, but removes all 'weight' attributes from the edges.

    Args:
        G: A NetworkX Graph or DiGraph object.

    Returns:
        A new NetworkX graph of the same type with all edge weights removed.
    """
    unweighted_G = G.__class__()
    unweighted_G.add_nodes_from(G.nodes)
    unweighted_G.add_edges_from(G.edges)
    return unweighted_G

# --- Null Model Builders ---

def build_er_random_network(n: int, m: int) -> nx.Graph:
    """
    Constructs an Erdős-Rényi (ER) random network.

    This model creates a graph with a specified number of nodes and edges,
    where the edges are placed uniformly at random.

    Args:
        n: The number of nodes.
        m: The number of edges.

    Returns:
        A NetworkX Graph object representing the ER random network.
    """
    # gnm_random_graph creates a graph with n nodes and m edges
    return nx.gnm_random_graph(n, m)