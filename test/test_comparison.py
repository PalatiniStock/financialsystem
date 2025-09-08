import pytest
import pandas as pd
import networkx as nx
import multinet as mnx

# Import the helper function to get our consistent sample data
from .helpers.sample_data import generate_sample_network_data

@pytest.fixture(scope="module")
def sample_networks_for_comparison():
    """
    Creates a dictionary of different networks for comparative analysis.
    """
    # Get the base 'Research' graph from our deterministic helper
    _, _, graph_dict = generate_sample_network_data(threshold=0.8)
    research_graph = graph_dict['Research']
    
    # Create a random graph with the same number of nodes and edges for comparison
    n = research_graph.number_of_nodes()
    m = research_graph.number_of_edges()
    random_graph = nx.gnm_random_graph(n, m, seed=42)
    
    # Create a denser version of the research graph
    _, _, dense_graph_dict = generate_sample_network_data(threshold=0.5)
    dense_research_graph = dense_graph_dict['Research']

    return {
        "Empirical Research": research_graph,
        "Dense Research": dense_research_graph,
        "Random ER": random_graph
    }

def test_compare_network_analyses(sample_networks_for_comparison):
    """
    Tests the main comparison function to ensure it produces correctly
    structured output DataFrames.
    """
    # Act
    net_props_df, node_props_df = mnx.compare_network_analyses(sample_networks_for_comparison)
    
    # Assert - Check Network Properties DataFrame
    assert isinstance(net_props_df, pd.DataFrame)
    # The number of rows should match the number of networks we passed in
    assert len(net_props_df) == len(sample_networks_for_comparison)
    assert 'avg_degree' in net_props_df.columns
    
    # Assert - Check Node Properties DataFrame
    assert isinstance(node_props_df, pd.DataFrame)
    # The top level of the index should contain our network names
    expected_networks = set(sample_networks_for_comparison.keys())
    actual_networks = set(node_props_df.index.get_level_values('network_name'))
    assert actual_networks == expected_networks
    assert 'betweenness_centrality' in node_props_df.columns
