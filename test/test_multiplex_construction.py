import pytest
import pandas as pd
import multinet as mnx

# Import the helper function to get our consistent sample data
from .helpers.sample_data import generate_sample_network_data

@pytest.fixture(scope="module")
def sample_data():
    """
    Provides consistent sample network data for all tests in this module.
    """
    _, adj_df, graph_dict = generate_sample_network_data(threshold=0.75)
    return {"adj_df": adj_df, "graph_dict": graph_dict}

def test_create_multi_adjacency_from_dict(sample_data):
    """
    Tests the creation of multi-adjacency matrices from a dictionary of graphs.
    """
    # Arrange
    graph_dict = sample_data["graph_dict"]
    
    # Act
    wt_madj, uwt_madj = mnx.create_multi_adjacency_matrices(graph_dict)
    
    # Assert
    assert isinstance(wt_madj, pd.DataFrame)
    assert isinstance(uwt_madj, pd.DataFrame)
    
    # For 3 layers and 7 nodes, we expect 7 multilinks (2^3 - 1)
    # The shape should be (num_multilinks * num_nodes, num_nodes)
    expected_rows = (2**3 - 1) * 7
    assert wt_madj.shape == (expected_rows, 7)
    assert uwt_madj.shape == (expected_rows, 7)
    assert '110' in wt_madj.index.get_level_values('multilink')

def test_create_multi_adjacency_from_dataframe(sample_data):
    """
    Tests the creation of multi-adjacency matrices from a DataFrame.
    """
    # Arrange
    adj_df = sample_data["adj_df"]
    
    # Act
    wt_madj, uwt_madj = mnx.create_multi_adjacency_matrices(adj_df)
    
    # Assert
    assert isinstance(wt_madj, pd.DataFrame)
    assert isinstance(uwt_madj, pd.DataFrame)
    
    expected_rows = (2**3 - 1) * 7
    assert wt_madj.shape == (expected_rows, 7)
    
    # --- THIS IS THE FIX ---
    # When using a DataFrame, layers are sorted alphabetically: ['Funding', 'Research', 'Social']
    # The CU-KU link is only on 'Funding' (weight 0.82)
    # The multilink for 'Funding'-only is therefore '100' in this sorted order.
    assert wt_madj.loc[('100', 'CU'), 'KU'] == pytest.approx(0.82)
    assert uwt_madj.loc[('100', 'CU'), 'KU'] == 1.0

