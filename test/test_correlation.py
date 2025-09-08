import pytest
import pandas as pd
import numpy as np
import multinet as mnx

@pytest.fixture
def sample_time_series():
    """Provides a sample time-series DataFrame for testing."""
    np.random.seed(42)
    data = np.random.randn(100, 10)
    columns = [f'V{i}' for i in range(10)]
    return pd.DataFrame(data, columns=columns)

def test_calculate_rmt_eigenvalue_bounds():
    """Tests the RMT eigenvalue bound calculation with known values."""
    n_rows, n_cols = 100, 10
    lambda_min, lambda_max = mnx.calculate_rmt_eigenvalue_bounds(n_rows, n_cols)
    q = n_rows / n_cols
    expected_min = (1 - 1/np.sqrt(q))**2
    expected_max = (1 + 1/np.sqrt(q))**2
    assert lambda_min == pytest.approx(expected_min)
    assert lambda_max == pytest.approx(expected_max)

def test_generate_shuffled_correlation_matrix(sample_time_series):
    """Tests the shuffled correlation matrix generator."""
    shuffled_corr = mnx.generate_shuffled_correlation_matrix(sample_time_series)
    assert isinstance(shuffled_corr, pd.DataFrame)
    assert shuffled_corr.shape == (10, 10)
    assert np.allclose(np.diag(shuffled_corr), 1.0)

def test_analyze_correlation_with_rmt():
    """
    Tests the main RMT analysis function to ensure it correctly identifies
    significant eigenvalues.
    """
    # Arrange
    n_rows, n_cols = 500, 5
    np.random.seed(42)
    data = np.random.randn(n_rows, n_cols - 1)
    df = pd.DataFrame(data, columns=['V0', 'V1', 'V2', 'V3'])
    df['V4'] = df['V0'] * 0.5 + df['V1'] * 0.5 # V4 is strongly correlated
    empirical_corr = df.corr()
    
    # Act
    results = mnx.analyze_correlation_with_rmt(empirical_corr, n_rows=n_rows)
    
    # Assert
    _, lambda_max = results['rmt_bounds']
    largest_eigenvalue = results['eigenvalues'][-1]
    
    # 1. The largest eigenvalue must be greater than the random max bound
    assert largest_eigenvalue > lambda_max
    
    # 2. We expect at least one significant eigenvalue
    assert results['n_significant_eigenvalues'] >= 1
    
    # --- THIS IS THE FIX ---
    # 3. The largest eigenvalue must be IN the list of significant eigenvalues.
    #    This is more robust than checking for its position.
    assert largest_eigenvalue in results['significant_eigenvalues']