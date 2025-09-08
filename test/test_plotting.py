import pytest
import networkx as nx
import multinet as mnx
import os

# Import the helper function to get our consistent sample data
from .helpers.sample_data import generate_sample_network_data

@pytest.fixture(scope="module")
def sample_graphs():
    """Provides the dictionary of sample layer graphs."""
    _, _, graph_dict = generate_sample_network_data(threshold=0.75)
    return graph_dict

def test_plot_network_smoke_test(sample_graphs, tmp_path):
    """
    Smoke test for plot_network. Verifies that it runs without errors.
    """
    # Arrange: Use a temporary directory provided by pytest for saving the file
    save_path = tmp_path / "single_layer_plot.png"
    
    # Act & Assert: The test passes if this code runs without raising an exception
    try:
        mnx.plot_network(sample_graphs['Research'], save_path=str(save_path))
        assert os.path.exists(save_path) # Check that the file was actually created
    except Exception as e:
        pytest.fail(f"plot_network raised an exception: {e}")


def test_plot_multiplex_network_smoke_test(sample_graphs, tmp_path):
    """
    Smoke test for plot_multiplex_network. Verifies that it runs without errors.
    """
    # Arrange
    save_path = tmp_path / "multiplex_plot.png"
    
    # Act & Assert
    try:
        mnx.plot_multiplex_network(sample_graphs, save_path=str(save_path))
        assert os.path.exists(save_path)
    except Exception as e:
        pytest.fail(f"plot_multiplex_network raised an exception: {e}")
