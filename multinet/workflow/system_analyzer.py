import pandas as pd
import numpy as np
from tqdm import tqdm
import multinet as mnx

class SystemAnalyzer:
    """
    A high-level class to orchestrate a complete complex systems analysis workflow.
    ... (docstring is unchanged) ...
    """
    def __init__(self, data: pd.DataFrame, data_type: str = 'timeseries'):
        """
        Initializes the SystemAnalyzer with the input data.
        ... (docstring is unchanged) ...
        """
        if data_type not in ['timeseries', 'adjacency']:
            raise ValueError("data_type must be 'timeseries' or 'adjacency'.")
        
        self.input_data = data
        self.data_type = data_type
        
        self.correlation_matrix = None
        self.rmt_results = None
        self.spectral_scan_results = None
        self.optimal_threshold = None
        self.layer_graphs = None
        self.analysis_results = None

        if self.data_type == 'timeseries':
            print("Calculating correlation matrix from time-series...")
            self.correlation_matrix = self.input_data.corr()
        else: # 'adjacency'
            self.correlation_matrix = self.input_data
            
    def run_preliminary_analysis(self, threshold_scan_steps: int = 50):
        """
        Performs RMT and a spectral entropy scan to inform network construction.
        """
        # ... (RMT analysis part is unchanged) ...
        if self.data_type != 'timeseries':
            print("Skipping RMT analysis (not applicable for adjacency matrix input).")
        else:
            print("Running Random Matrix Theory (RMT) analysis...")
            n_rows = self.input_data.shape[0]
            self.rmt_results = mnx.analyze_correlation_with_rmt(self.correlation_matrix, n_rows)
            print(f"RMT analysis complete. Found {self.rmt_results['n_significant_eigenvalues']} significant eigenvalues.")

        print(f"Running spectral entropy scan across {threshold_scan_steps} thresholds...")
        
        # --- THIS IS THE FIX ---
        # Select the correct, purely numerical matrix for the spectral scan.
        matrix_for_scan = None
        if 'layer' in self.correlation_matrix.columns:
            # For multi-layer adjacency, use the first layer as a representative sample.
            # Crucially, we drop the 'layer' column before passing it to the network builder.
            first_layer_name = self.correlation_matrix['layer'].unique()[0]
            matrix_for_scan = self.correlation_matrix[
                self.correlation_matrix['layer'] == first_layer_name
            ].drop(columns='layer')
        else:
            # For single-layer or timeseries, the matrix is already purely numerical.
            matrix_for_scan = self.correlation_matrix
        
        entropies = []
        thresholds = np.linspace(0.01, 0.99, threshold_scan_steps)

        for thr in tqdm(thresholds, desc="Spectral Scan"):
            G = mnx.build_threshold_network(matrix_for_scan, thr) # Now passing a clean matrix
            entropy = mnx.compute_spectral_entropy(G)
            entropies.append(entropy)
            
        self.spectral_scan_results = pd.DataFrame({
            'threshold': thresholds,
            'spectral_entropy': entropies
        }).dropna()
        
        if not self.spectral_scan_results.empty:
            self.optimal_threshold = self.spectral_scan_results.loc[
                self.spectral_scan_results['spectral_entropy'].idxmax()
            ]['threshold']
            print(f"Spectral scan complete. Optimal threshold identified: {self.optimal_threshold:.3f}")
            
    # ... (rest of the class is unchanged) ...
    def build_networks(self, threshold: float = None):
        """
        Builds the single-layer networks using a specified or optimal threshold.
        """
        if threshold is None:
            if self.optimal_threshold is None:
                raise RuntimeError("Must run preliminary analysis or provide a threshold.")
            threshold_to_use = self.optimal_threshold
        else:
            threshold_to_use = threshold

        print(f"Building networks with threshold: {threshold_to_use:.3f}...")
        
        if 'layer' in self.correlation_matrix.columns:
             self.layer_graphs = {}
             for layer_name, layer_df in self.correlation_matrix.groupby('layer'):
                 corr_mat = layer_df.drop(columns='layer')
                 self.layer_graphs[layer_name] = mnx.build_threshold_network(corr_mat, threshold_to_use)
        else:
            self.layer_graphs = {
                'single_layer': mnx.build_threshold_network(self.correlation_matrix, threshold_to_use)
            }
        print(f"Network construction complete. {len(self.layer_graphs)} layer(s) built.")

    def run_full_analysis(self):
        """
        Runs a comprehensive analysis on the constructed networks.
        """
        if self.layer_graphs is None:
            raise RuntimeError("Must build networks before running analysis.")
            
        print("Running single-layer and multiplex analyses...")
        layer_properties = {}
        for layer_name, G in self.layer_graphs.items():
            analyzer = mnx.NetworkAnalyzer(G)
            layer_properties[layer_name] = analyzer.run_all_analyses()
            
        multiplex_properties = {}
        if len(self.layer_graphs) > 1:
            wt_madj, uwt_madj = mnx.create_multi_adjacency_matrices(self.layer_graphs)
            m_analyzer = mnx.MultiplexAnalyzer(uwt_madj, wt_madj)
            multiplex_properties['multidegree'] = m_analyzer.get_multidegree()
            multiplex_properties['multistrength'] = m_analyzer.get_multistrength()
            multiplex_properties['overlap'] = m_analyzer.get_average_overlap()
            multiplex_properties['uniqueness'] = m_analyzer.get_uniqueness()
        
        self.analysis_results = {
            'layer_analysis': layer_properties,
            'multiplex_analysis': multiplex_properties
        }
        print("Full analysis complete.")

    def get_results(self) -> dict:
        """Returns all computed results in a structured dictionary."""
        return {
            "rmt_results": self.rmt_results,
            "spectral_scan_results": self.spectral_scan_results,
            "optimal_threshold": self.optimal_threshold,
            "layer_graphs": self.layer_graphs,
            "analysis_results": self.analysis_results
        }

