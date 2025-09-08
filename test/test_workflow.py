import pytest
import pandas as pd
import numpy as np
import multinet as mnx

@pytest.fixture(scope="module")
def sample_timeseries_data():
    """Provides a sample multi-layer time-series DataFrame for testing."""
    np.random.seed(42)
    nodes = [f'V{i}' for i in range(10)]
    layers = ['SensorA', 'SensorB']
    
    ts_data = pd.DataFrame(np.random.rand(200, 10), columns=nodes)
    ts_data['V1'] += ts_data['V0'] * 1.5
    ts_data['V5'] -= ts_data['V4'] * 1.2
    
    df_a = ts_data.copy()
    df_a['layer'] = layers[0]
    
    df_b = ts_data.copy()
    df_b['V8'] += df_b['V7'] * 1.8 
    df_b['layer'] = layers[1]
    
    # Return a long-form DataFrame with a 'layer' COLUMN
    return pd.concat([df_a, df_b], ignore_index=True)


def test_system_analyzer_single_layer_workflow(sample_timeseries_data):
    """
    Tests the SystemAnalyzer class with a single-layer time-series input.
    """
    # --- THIS IS THE FIX ---
    # Arrange: Correctly prepare a single-layer time-series DataFrame.
    # We drop the 'layer' column to simulate a simple time-series input.
    single_layer_ts = sample_timeseries_data.drop(columns=['layer'])

    # Act: Instantiate and run the full workflow
    analyzer = mnx.SystemAnalyzer(single_layer_ts, data_type='timeseries')
    analyzer.run_preliminary_analysis(threshold_scan_steps=10) # Low steps for speed
    analyzer.build_networks()
    analyzer.run_full_analysis()
    
    results = analyzer.get_results()

    # Assert: Check that all stages produced output for a single layer
    assert isinstance(results['rmt_results'], dict)
    assert 'single_layer' in results['layer_graphs']
    assert not results['analysis_results']['multiplex_analysis'] # Should be empty


def test_system_analyzer_multi_layer_workflow(sample_timeseries_data):
    """
    Tests the SystemAnalyzer class with a multi-layer adjacency matrix input.
    """
    # Arrange: Create a multi-layer correlation matrix from the time-series
    all_corrs = []
    for layer, group in sample_timeseries_data.groupby('layer'):
        corr_matrix = group.drop(columns='layer').corr()
        corr_matrix['layer'] = layer
        all_corrs.append(corr_matrix)
    multi_layer_corr_df = pd.concat(all_corrs)

    # Act: Instantiate the analyzer with 'adjacency' data type and run
    analyzer = mnx.SystemAnalyzer(multi_layer_corr_df, data_type='adjacency')
    analyzer.run_preliminary_analysis(threshold_scan_steps=10)
    analyzer.build_networks()
    analyzer.run_full_analysis()

    results = analyzer.get_results()

    # Assert: Check that all stages produced output for multiple layers
    assert results['rmt_results'] is None # RMT is skipped for adjacency input
    assert 'SensorA' in results['layer_graphs']
    assert 'SensorB' in results['layer_graphs']
    assert 'multiplex_analysis' in results['analysis_results']
    assert 'multidegree' in results['analysis_results']['multiplex_analysis']

