import pandas as pd
import numpy as np
import networkx as nx
import multinet as mnx
from tqdm import tqdm  # For progress bars on long simulations

# def _generate_shuffled_network(time_series_df: pd.DataFrame, threshold: float) -> nx.Graph:
#     """
#     Null Model 1: Creates a network from a column-shuffled time-series.
#     This preserves the distribution of each variable but destroys correlations.
#     """
#     shuffled_df = time_series_df.copy()
#     for col in shuffled_df.columns:
#         np.random.shuffle(shuffled_df[col].values)
    
#     corr_matrix = shuffled_df.corr()
#     return mnx.build_threshold_network(corr_matrix, threshold=threshold)

# def _generate_wishart_network(n_rows: int, n_cols: int, threshold: float) -> nx.Graph:
#     """
#     Null Model 2: Creates a network from a random Wishart correlation matrix.
#     This simulates a system with no true underlying correlations.
#     """
#     random_data = np.random.randn(n_rows, n_cols)
#     random_df = pd.DataFrame(random_data, columns=[f'V{i}' for i in range(n_cols)])
#     corr_matrix = random_df.corr()
#     return mnx.build_threshold_network(corr_matrix, threshold=threshold)

# def _generate_er_network(n_nodes: int, n_edges: int) -> nx.Graph:
#     """
#     Null Model 3: Creates an Erdős-Rényi random graph with the same N and M
#     as the empirical network.
#     """
#     return mnx.build_er_random_network(n=n_nodes, m=n_edges)

def run_null_model_benchmark(
    time_series_df: pd.DataFrame,
    threshold: float,
    num_samples: int = 100,
    models_to_run: list = None  # <-- The signature is changed here
) -> pd.DataFrame:
    """
    Performs a full benchmark analysis by comparing an empirical network against
    a suite of null models.

    Args:
        time_series_df: DataFrame where rows are time points and columns are variables.
        threshold: The correlation threshold for network construction.
        num_samples: The number of random samples to generate for each null model.
        models_to_run: A list of null models to run. 
                       Defaults to ['shuffle', 'wishart', 'er'].

    Returns:
        A pandas DataFrame summarizing the network properties of the empirical
        network and the mean/std of the properties for each null model.
    """
    # --- THIS IS THE FIX ---
    # Handle the default argument safely. This is the robust Python pattern.
    if models_to_run is None:
        models_to_run = ['shuffle', 'wishart', 'er']
    
    # --- 1. Analyze the Empirical Network ---
    print("Analyzing empirical network...")
    empirical_corr = time_series_df.corr()
    G_empirical = mnx.build_threshold_network(empirical_corr, threshold)
    empirical_props = mnx.compute_network_properties(G_empirical).iloc[0].to_dict()
    
    results = {'empirical': empirical_props}
    
    # --- 2. Run selected null models ---
    for model_name in models_to_run:
        print(f"Running null model: {model_name} ({num_samples} samples)...")
        model_props_list = []
        
        # Using tqdm for a progress bar
        for _ in tqdm(range(num_samples), desc=f"{model_name} model"):
            props = {}
            if model_name == 'shuffle':
                shuffled_corr = mnx.generate_shuffled_correlation_matrix(time_series_df)
                G_shuffled = mnx.build_threshold_network(shuffled_corr, threshold)
                props = mnx.compute_network_properties(G_shuffled).iloc[0].to_dict()
            
            elif model_name == 'wishart':
                n_rows, n_cols = time_series_df.shape
                wishart_corr = mnx.generate_wishart_correlation_matrix(n_rows, n_cols)
                G_wishart = mnx.build_threshold_network(wishart_corr, threshold)
                props = mnx.compute_network_properties(G_wishart).iloc[0].to_dict()

            elif model_name == 'er':
                n_nodes = empirical_props['nodes']
                m_edges = empirical_props['edges']
                if n_nodes > 0 and m_edges > 0:
                    G_er = mnx.build_er_random_network(n=int(n_nodes), m=int(m_edges))
                    props = mnx.compute_network_properties(G_er).iloc[0].to_dict()
                else:
                    # Handle case with no edges
                    props = {prop: np.nan for prop in empirical_props.keys()}

            if props:
                model_props_list.append(props)
        
        # Aggregate results for this model
        if model_props_list:
            df_model_props = pd.DataFrame(model_props_list)
            results[f'{model_name}_mean'] = df_model_props.mean().to_dict()
            results[f'{model_name}_std'] = df_model_props.std().to_dict()

    # --- 3. Compile and return report ---
    report_df = pd.DataFrame(results).T
    return report_df