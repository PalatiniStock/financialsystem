import pytest
import pandas as pd
import networkx as nx
import multinet as mnx

@pytest.fixture
def barbell_graph():
    """
    Creates a barbell graph, which is a perfect test case for perturbation.
    It consists of two cliques connected by a single bridge path.
    The node on the bridge path is the most critical.
    """
    # Two cliques of 4 nodes each, connected by a path of 1 node
    return nx.barbell_graph(m1=4, m2=1)

def test_run_node_perturbation_analysis(barbell_graph):
    """
    Tests the node perturbation analysis function on a barbell graph.
    """
    # Arrange: The barbell graph has nodes 0-3 in one clique, 5-8 in the other,
    # and node 4 is the critical bridge connecting them.

    # Act: Run the perturbation analysis
    report_df = mnx.run_node_perturbation_analysis(barbell_graph)

    # Assert:
    # 1. The output should be a DataFrame
    assert isinstance(report_df, pd.DataFrame)
    
    # 2. The index should contain all the nodes from the original graph
    assert set(report_df.index) == set(barbell_graph.nodes())
    
    # 3. The most critical assertion:
    # Removing the bridge node (node 4) should split the graph into 2 components.
    # Removing any other node should leave it as 1 component.
    assert report_df.loc[4, 'num_connected_components'] == 2
    
    # Check a non-critical node from one of the cliques (e.g., node 0)
    assert report_df.loc[0, 'num_connected_components'] == 1
    
    # 4. Check global efficiency
    # The efficiency should drop the MOST when the bridge node (4) is removed.
    efficiency_after_removing_bridge = report_df.loc[4, 'global_efficiency']
    efficiency_after_removing_other = report_df.loc[0, 'global_efficiency']
    
    assert efficiency_after_removing_bridge < efficiency_after_removing_other
