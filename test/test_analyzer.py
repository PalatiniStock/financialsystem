import pytest
import pandas as pd
import networkx as nx
import multinet as mnx

# Import the helper function to get our consistent sample data
from .helpers.sample_data import generate_sample_network_data

@pytest.fixture(scope="module")
def sample_graphs():
    """
    Provides a consistent dictionary of sample graphs for testing.
    This fixture is scoped to the module, so the data is generated only once.
    """
    _, _, graph_dict = generate_sample_network_data(threshold=0.75)
    return graph_dict

def test_network_analyzer_initialization(sample_graphs):
    """
    Tests that the NetworkAnalyzer class initializes correctly with a valid graph
    and raises an error with invalid input.
    """
    # Arrange
    research_graph = sample_graphs['Research']

    # Act: Initialize with a valid graph
    analyzer = mnx.NetworkAnalyzer(research_graph)
    
    # Assert: Check that the graph is stored correctly
    assert isinstance(analyzer.G, nx.Graph)
    assert analyzer.G.number_of_nodes() == 7

    # Act & Assert: Check that it raises a TypeError for invalid input
    with pytest.raises(TypeError, match="Input must be a NetworkX Graph or DiGraph object."):
        mnx.NetworkAnalyzer("not a graph")

def test_get_network_properties(sample_graphs):
    """
    Tests the get_network_properties method of the NetworkAnalyzer.
    """
    # Arrange
    research_graph = sample_graphs['Research']
    analyzer = mnx.NetworkAnalyzer(research_graph)

    # Act
    props_df = analyzer.get_network_properties()

    # Assert
    assert isinstance(props_df, pd.DataFrame)
    assert props_df.shape[0] == 1 # Should be a single-row DataFrame
    assert 'avg_degree' in props_df.columns
    assert 'avg_clustering' in props_df.columns
    
    # Check a specific, known value for our deterministic data
    # The 'Research' graph has 2 edges, 7 nodes. Avg degree = 2*E/N = 4/7
    assert props_df['avg_degree'].iloc[0] == pytest.approx(4 / 7)

def test_get_node_properties(sample_graphs):
    """
    Tests the get_node_properties method of the NetworkAnalyzer.
    """
    # Arrange
    research_graph = sample_graphs['Research']
    analyzer = mnx.NetworkAnalyzer(research_graph)

    # Act
    node_props_df = analyzer.get_node_properties()

    # Assert
    assert isinstance(node_props_df, pd.DataFrame)
    assert node_props_df.shape[0] == 7 # One row for each node
    assert 'degree_centrality' in node_props_df.columns
    assert 'betweenness_centrality' in node_props_df.columns

    # Check that the index is correctly named 'node'
    assert node_props_df.index.name == 'node'

def test_run_all_analyses_caches_results(sample_graphs):
    """
    Tests that run_all_analyses returns the correct structure and that
    the results are cached (i.e., the underlying functions are only called once).
    """
    # Arrange
    research_graph = sample_graphs['Research']
    analyzer = mnx.NetworkAnalyzer(research_graph)

    # Act
    all_results = analyzer.run_all_analyses()

    # Assert: Check the structure of the returned dictionary
    assert isinstance(all_results, dict)
    assert 'network_properties' in all_results
    assert 'node_properties' in all_results
    assert 'spectral_properties' in all_results
    assert isinstance(all_results['network_properties'], pd.DataFrame)

    # Assert: Check that the results are cached
    # The internal attributes should now be populated
    assert analyzer._network_props is not None
    assert analyzer._node_props is not None

    # Call a specific getter again
    props_df_again = analyzer.get_network_properties()
    # It should be the *exact same object* from the cache, not a new one
    assert props_df_again is all_results['network_properties']
