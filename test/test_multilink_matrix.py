import pytest
import pandas as pd
import numpy as np
import networkx as nx
import multinet as mnx

# Import the helper function
from .helpers.sample_data import generate_sample_network_data

@pytest.fixture(scope="module")
def sample_data():
    """
    Provides consistent sample network data for all tests in this module.
    """
    _, adj_df, graph_dict = generate_sample_network_data(threshold=0.75)
    return {"adj_df": adj_df, "graph_dict": graph_dict}

def test_compute_multilink_matrix_from_dict(sample_data):
    """
    Tests the computation of the multilink matrix from a dictionary of graphs,
    ensuring layer order is respected.
    """
    # Arrange
    graph_dict = sample_data["graph_dict"]
    # Define a specific order to ensure the binary representation is predictable
    layer_order = ['Research', 'Social', 'Funding']
    
    # Act
    multilink_matrix, multilink_map = mnx.compute_multilink_matrix(graph_dict, layer_order=layer_order)
    
    # Assert
    assert isinstance(multilink_matrix, pd.DataFrame)
    assert multilink_matrix.shape == (7, 7)
    
    assert isinstance(multilink_map, dict)
    # Check that the mapping is correct for our specified order
    assert multilink_map[4] == '100'  # Research
    assert multilink_map[2] == '010'  # Social
    assert multilink_map[1] == '001'  # Funding

    # Assert a specific known multilink ID
    # With our layer order, a link only on 'Research' ('100') should be ID 4
    assert multilink_matrix.loc['CU', 'MU'] == 4

    # A link only on 'Funding' ('001') should be ID 1
    assert multilink_matrix.loc['CU', 'KU'] == 1

def test_compute_multilink_matrix_from_dataframe(sample_data):
    """
    Tests the computation of the multilink matrix from a DataFrame.
    """
    # Arrange
    adj_df = sample_data["adj_df"]
    # Alphabetical order will be ['Funding', 'Research', 'Social']
    
    # Act
    multilink_matrix, _ = mnx.compute_multilink_matrix(adj_df)
    
    # Assert
    assert multilink_matrix.shape == (7, 7)
    # A link only on 'Research' is now the middle bit ('010') -> ID 2
    assert multilink_matrix.loc['CU', 'MU'] == 2

def test_compute_multilink_matrix_from_numpy(sample_data):
    """
    Tests the computation of the multilink matrix from a 3D NumPy array.
    """
    # Arrange
    graph_dict = sample_data["graph_dict"]
    layer_order = ['Research', 'Social', 'Funding']
    
    # Create a unified, sorted node list for consistent matrix creation
    all_nodes = sorted(list(graph_dict['Research'].nodes()))

    # Create a 3D numpy array from the graphs
    adj_arrays = [nx.to_numpy_array(graph_dict[layer], nodelist=all_nodes) for layer in layer_order]
    numpy_input = np.stack(adj_arrays, axis=0)

    # Act
    multilink_matrix, _ = mnx.compute_multilink_matrix(numpy_input, layer_order=layer_order)
    
    # Assert
    assert isinstance(multilink_matrix, pd.DataFrame)

    # --- THIS IS THE FIX ---
    # The sorted node list is ['CMU', 'CU', 'KKU', 'KU', 'MU', 'PSU', 'TU']
    # 'CU' is at index 1, 'MU' is at index 4.
    # The link between them is 'Research'-only ('100'), which is ID 4.
    assert multilink_matrix.iloc[1, 4] == 4