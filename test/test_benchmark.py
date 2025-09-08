import pytest
import pandas as pd
import numpy as np
import multinet as mnx

def test_run_null_model_benchmark():
    """
    A smoke test for the null model benchmark pipeline that provides detailed
    feedback on failure.
    """
    # --- 1. Arrange ---
    np.random.seed(42)
    sample_ts = pd.DataFrame(np.random.rand(100, 10), 
                             columns=[f'V{i}' for i in range(10)])
    sample_ts['V0'] = sample_ts['V1'] * 2
    
    models_to_run = ['shuffle', 'er']

    # --- 2. Act ---
    report_df = mnx.run_null_model_benchmark(
        time_series_df=sample_ts,
        threshold=0.8,
        num_samples=5, # Keep samples low for a quick test
        models_to_run=models_to_run
    )
    
    # --- 3. Assert ---
    assert isinstance(report_df, pd.DataFrame)
    
    # --- THIS IS THE DEFINITIVE FIX ---
    # Create the expected set of index labels
    expected_index = {'empirical'}
    for model in models_to_run:
        expected_index.add(f'{model}_mean')
        expected_index.add(f'{model}_std')
        
    actual_index = set(report_df.index)

    # Check if the sets are equal. If not, provide a detailed failure message.
    if actual_index != expected_index:
        missing_rows = expected_index - actual_index
        extra_rows = actual_index - expected_index
        
        error_message = "Benchmark report index does not match expected index.\n"
        if missing_rows:
            error_message += f"--> Missing rows: {sorted(list(missing_rows))}\n"
        if extra_rows:
            error_message += f"--> Unexpected extra rows: {sorted(list(extra_rows))}\n"
            
        pytest.fail(error_message)

    # If the test passes the check above, we can proceed with other assertions
    assert 'avg_degree' in report_df.columns
    assert not report_df['avg_degree'].isnull().all()