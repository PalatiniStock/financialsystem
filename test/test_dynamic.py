import pytest
import networkx as nx
import multinet as mnx

def test_calculate_jaccard_similarity():
    """
    Tests the Jaccard similarity function with predictable graphs.
    """
    # Arrange: Create two graphs that share some edges
    G1 = nx.Graph()
    G1.add_edges_from([(1, 2), (2, 3), (3, 4)]) # 3 edges

    G2 = nx.Graph()
    G2.add_edges_from([(2, 3), (3, 4), (4, 5)]) # 3 edges
    
    # Intersection: {(2, 3), (3, 4)} -> size = 2
    # Union: {(1, 2), (2, 3), (3, 4), (4, 5)} -> size = 4
    # Expected Jaccard = 2 / 4 = 0.5
    
    # Act
    similarity = mnx.calculate_jaccard_similarity(G1, G2)
    
    # Assert
    assert similarity == pytest.approx(0.5)

    # Test identical graphs
    assert mnx.calculate_jaccard_similarity(G1, G1) == pytest.approx(1.0)
    
    # Test completely different graphs
    G3 = nx.Graph()
    G3.add_edges_from([(10, 11), (11, 12)])
    assert mnx.calculate_jaccard_similarity(G1, G3) == pytest.approx(0.0)
