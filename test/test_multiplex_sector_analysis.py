import pytest
import pandas as pd
import multinet as mnx

# Import the helper function to get our consistent sample data
from .helpers.sample_data import generate_sample_network_data

@pytest.fixture(scope="module")
def sample_multi_adjacency_matrices():
    """
    Provides the weighted and unweighted multi-adjacency matrices for testing.
    This is generated once for all tests in this file.
    """
    # Arrange: Get the base graph data
    _, _, graph_dict = generate_sample_network_data(threshold=0.75)
    
    # Act: Create the matrices
    wt_madj, uwt_madj = mnx.create_multi_adjacency_matrices(graph_dict)
    
    return wt_madj, uwt_madj

def test_sector_analysis_on_single_multilink(sample_multi_adjacency_matrices):
    """
    Tests the full workflow of applying sector analysis to a specific multilink.
    """
    # Arrange: Get the multi-adjacency matrix and define sectors
    wt_madj, _ = sample_multi_adjacency_matrices
    
    sector_map = {
        'CU': 'Bangkok', 'MU': 'Bangkok', 'KU': 'Bangkok', 'TU': 'Bangkok',
        'CMU': 'Regional', 'KKU': 'Regional', 'PSU': 'Regional'
    }
    
    # We want to analyze the 'Research' only multilink, which corresponds to '100'
    # because of the alphabetical sorting of layers ['Funding', 'Research', 'Social']
    research_multilink_id = '010' # F=0, R=1, S=0

    # Act: 
    # 1. Extract the graph for just the 'Research' multilink
    G_research = mnx.get_graph_for_multilink(wt_madj, research_multilink_id)
    
    # 2. Add sector attributes to this specific graph
    mnx.add_sector_attributes(G_research, sector_map)
    
    # 3. Calculate sector connectivity for this multilink graph
    connectivity_matrix = mnx.calculate_sector_connectivity(G_research, normalize=False)
    
    # Assert:
    # The results should be identical to the single-layer 'Research' analysis
    # from our other test file (test_sector_analysis.py)
    
    # Inter-sector link: CU-CMU (weight 0.85)
    assert connectivity_matrix.loc['Bangkok', 'Regional'] == pytest.approx(0.85)
    
    # Intra-sector link: CU-MU (weight 0.95), doubled for symmetry
    assert connectivity_matrix.loc['Bangkok', 'Bangkok'] == pytest.approx(0.95 * 2)

    # The 'Regional' sector has no internal links in the 'Research' layer
    assert connectivity_matrix.loc['Regional', 'Regional'] == 0.0
