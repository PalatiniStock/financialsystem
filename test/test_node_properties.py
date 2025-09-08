import pytest
import pandas as pd
import networkx as nx
import multinet as mnx

@pytest.fixture
def barbell_graph_fixture():
    """
    Creates a barbell graph, which has a clear core and periphery.
    It consists of two 5-node cliques connected by a 3-node path.
    Nodes on the path (5, 6, 7) are the core.
    Nodes in the cliques (0-4 and 8-12) are the periphery.
    """
    return nx.barbell_graph(m1=5, m2=3)

def test_compute_core_periphery_properties(barbell_graph_fixture):
    """
    Tests the k-core decomposition function on a barbell graph.
    """
    # Arrange
    G = barbell_graph_fixture
    
    # Act
    props_df = mnx.compute_core_periphery_properties(G)
    
    # Assert
    assert isinstance(props_df, pd.DataFrame)
    
    # In a barbell_graph(5, 3), the main core (nodes on the bridge) will have a
    # k-core number of 2. The peripheral nodes in the cliques will have a
    # higher k-core number of 4. Let's find the main core based on degree.
    # The nodes with the lowest degree are the true core bridge nodes here.
    # Node 6 is the central bridge node.
    
    # Re-evaluating the structure: the densest part is the core.
    # The cliques (nodes 0-4 and 8-12) are the core. The path is the periphery.
    max_k_core = props_df['k_core_number'].max()
    assert max_k_core == 4 # The k-core of a 5-clique is 4.

    # Check a core node (node 0, in the first clique)
    assert props_df.loc[0, 'k_core_number'] == max_k_core
    assert props_df.loc[0, 'is_core'] == True

    # Check a peripheral node (node 6, the middle of the bridge path)
    assert props_df.loc[6, 'k_core_number'] < max_k_core
    assert props_df.loc[6, 'is_core'] == False

def test_integration_in_network_analyzer(barbell_graph_fixture):
    """
    Tests that the core properties are correctly integrated into the main
    NetworkAnalyzer class using a barbell graph.
    """
    # Act
    analyzer = mnx.NetworkAnalyzer(barbell_graph_fixture)
    node_props = analyzer.get_node_properties()
    
    # Assert
    assert 'k_core_number' in node_props.columns
    assert 'is_core' in node_props.columns
    
    # Check a core node (node 0)
    assert node_props.loc[0, 'is_core'] == True
    
    # Check a peripheral node (node 6)
    assert node_props.loc[6, 'is_core'] == False

