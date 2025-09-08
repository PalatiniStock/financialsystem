import pytest
import pandas as pd
import multinet as mnx

# Import the helper function
from .helpers.sample_data import generate_sample_network_data

@pytest.fixture(scope="module")
def analyzer_fixture():
    """
    Provides an initialized MultiplexAnalyzer instance and its inputs for testing.
    This is a setup fixture that runs once for all tests in this file.
    """
    # Arrange: Generate the base data
    _, _, graph_dict = generate_sample_network_data(threshold=0.75)
    
    # Act: Create the multi-adjacency matrices needed for the analyzer
    wt_madj, uwt_madj = mnx.create_multi_adjacency_matrices(graph_dict)
    
    # Create the analyzer instance
    analyzer = mnx.MultiplexAnalyzer(uwt_madj, wt_madj)
    
    # Provide both the analyzer and its inputs to the tests
    return {"analyzer": analyzer, "uwt_madj": uwt_madj, "wt_madj": wt_madj}

def test_multiplex_analyzer_initialization(analyzer_fixture):
    """Tests that the MultiplexAnalyzer initializes correctly."""
    analyzer = analyzer_fixture["analyzer"]
    assert analyzer is not None
    assert isinstance(analyzer.multi_adj, pd.DataFrame)
    assert isinstance(analyzer.multi_adj_wt, pd.DataFrame)

def test_get_multidegree(analyzer_fixture):
    """Tests the multidegree calculation."""
    # Arrange
    analyzer = analyzer_fixture["analyzer"]
    
    # Act
    multidegree_df = analyzer.get_multidegree()
    
    # Assert
    assert isinstance(multidegree_df, pd.DataFrame)
    assert multidegree_df.shape == (7, 7) # 7 multilinks, 7 nodes
    
    # Based on our data, in the 'Research'-only multilink ('100'),
    # CU should have a degree of 2 (connected to MU and CMU).
    # The default alphabetical layer order is ['Funding', 'Research', 'Social']
    # so 'Research'-only is multilink '010'.
    assert multidegree_df.loc['010', 'CU'] == 2

def test_get_multistrength(analyzer_fixture):
    """Tests the multistrength calculation."""
    # Arrange
    analyzer = analyzer_fixture["analyzer"]
    
    # Act
    multistrength_df = analyzer.get_multistrength()
    
    # Assert
    assert isinstance(multistrength_df, pd.DataFrame)
    
    # For the 'Research'-only multilink ('010'), the strength of CU should be
    # the sum of its weights to MU (0.95) and CMU (0.85).
    expected_strength = 0.95 + 0.85
    assert multistrength_df.loc['010', 'CU'] == pytest.approx(expected_strength)

def test_multistrength_raises_error(analyzer_fixture):
    """
    Tests that get_multistrength raises a ValueError if no weighted matrix was provided.
    """
    # Arrange: Create an analyzer without a weighted matrix
    uwt_madj = analyzer_fixture["uwt_madj"]
    analyzer_no_weights = mnx.MultiplexAnalyzer(uwt_madj) # multi_adj_wt is None

    # Act & Assert
    with pytest.raises(ValueError, match="Weighted adjacency matrix"):
        analyzer_no_weights.get_multistrength()

def test_get_uniqueness(analyzer_fixture):
    """Tests the uniqueness calculation."""
    analyzer = analyzer_fixture["analyzer"]
    uniqueness_df = analyzer.get_uniqueness()
    
    assert isinstance(uniqueness_df, pd.DataFrame)
    # The sum of all uniqueness ratios should be 1.0
    assert uniqueness_df['uniqueness_ratio'].sum() == pytest.approx(1.0)
