import pytest
import pandas as pd
import multinet as mnx
import networkx as nx

# Import the helper function to get our consistent sample data
from .helpers.sample_data import generate_sample_network_data

@pytest.fixture(scope="module")
def sample_graph_with_sectors():
    """
    Provides a sample graph with sector attributes already added.
    """
    # Arrange: Get the base graph data
    _, _, graph_dict = generate_sample_network_data(threshold=0.75)
    
    # Use one layer for simplicity in this test
    G = graph_dict['Research'].copy()

    # Define a sector mapping for our sample nodes
    sector_map = {
        'CU': 'Bangkok', 'MU': 'Bangkok', 'KU': 'Bangkok', 'TU': 'Bangkok',
        'CMU': 'Regional', 'KKU': 'Regional', 'PSU': 'Regional'
    }
    
    # Add the attributes
    mnx.add_sector_attributes(G, sector_map)
    return G

def test_add_sector_attributes(sample_graph_with_sectors):
    """
    Tests that the 'sector' attribute is correctly added to nodes.
    """
    # Arrange
    G = sample_graph_with_sectors
    
    # Assert
    assert G.nodes['CU']['sector'] == 'Bangkok'
    assert G.nodes['CMU']['sector'] == 'Regional'
    assert 'sector' in G.nodes['KU']

def test_calculate_sector_connectivity_raw(sample_graph_with_sectors):
    """
    Tests the raw sum of weights for sector connectivity (unnormalized).
    """
    # Arrange
    G = sample_graph_with_sectors
    
    # Act
    connectivity_matrix = mnx.calculate_sector_connectivity(G, normalize=False)
    
    # Assert
    assert isinstance(connectivity_matrix, pd.DataFrame)
    assert list(connectivity_matrix.columns) == ['Bangkok', 'Regional']
    
    # Based on sample_data, the only inter-sector link on the Research layer
    # is CU-CMU with weight 0.85. The connection is symmetric.
    assert connectivity_matrix.loc['Bangkok', 'Regional'] == pytest.approx(0.85)
    assert connectivity_matrix.loc['Regional', 'Bangkok'] == pytest.approx(0.85)

    # The only intra-sector link in 'Bangkok' is CU-MU with weight 0.95.
    # The matrix diagonal is counted once.
    assert connectivity_matrix.loc['Bangkok', 'Bangkok'] == pytest.approx(0.95 * 2)

def test_calculate_sector_connectivity_normalized(sample_graph_with_sectors):
    """
    Tests the normalized density for sector connectivity.
    """
    # Arrange
    G = sample_graph_with_sectors
    
    # Act
    density_matrix = mnx.calculate_sector_connectivity(G, normalize=True)

    # Assert
    # Check that all values are between 0 and 1
    assert (density_matrix >= 0).all().all() and (density_matrix <= 1).all().all()

    # Calculate expected density for Bangkok <-> Regional
    # One link (CU-CMU) with weight 0.85.
    # 4 Bangkok nodes, 3 Regional nodes. Max links = 4 * 3 = 12
    expected_density = 0.85 / 12
    assert density_matrix.loc['Bangkok', 'Regional'] == pytest.approx(expected_density)

def test_connectivity_raises_error_no_attributes():
    """
    Tests that the function raises a ValueError if nodes have no sector attribute.
    """
    # Arrange: Create a simple graph without attributes
    G = nx.path_graph(3)
    
    # Act & Assert
    with pytest.raises(ValueError, match="Nodes in the graph do not have a 'sector' attribute"):
        mnx.calculate_sector_connectivity(G)
