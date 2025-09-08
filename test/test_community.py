import pytest
import networkx as nx
import multinet as mnx

@pytest.fixture
def caveman_graph():
    """
    Creates a relaxed caveman graph, which is designed to have clear communities.
    This fixture creates 3 cliques of 5 nodes each.
    """
    return nx.relaxed_caveman_graph(l=3, k=5, p=0.5 , seed=42)

def test_detect_communities(caveman_graph):
    """
    Tests the Louvain community detection algorithm.
    """
    # Act
    community_map = mnx.detect_communities(caveman_graph)
    
    # Assert
    assert isinstance(community_map, dict)
    assert len(community_map) == caveman_graph.number_of_nodes()
    
    # In a caveman_graph(3, 5), nodes 0-4 are in the first clique, 5-9 in the second, etc.
    # We expect nodes within the same original clique to be in the same community.
    community_of_node_0 = community_map[0]
    assert community_map[1] == community_of_node_0
    assert community_map[4] == community_of_node_0
    
    community_of_node_5 = community_map[5]
    assert community_map[6] == community_of_node_5
    
    # We expect nodes from different original cliques to be in different communities.
    assert community_of_node_0 != community_of_node_5
