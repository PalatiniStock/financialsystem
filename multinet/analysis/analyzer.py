import networkx as nx
import pandas as pd
from . import network_properties, node_properties
from ..spectral import spectral

class NetworkAnalyzer:
    """
    A class to perform a comprehensive analysis of a single-layer network.

    This class encapsulates a NetworkX graph and provides methods to compute
    various network-level, node-level, and spectral properties. It caches
    results to avoid re-computation.
    """
    def __init__(self, G: nx.Graph):
        """
        Initializes the NetworkAnalyzer with a NetworkX graph.

        Args:
            G: A NetworkX Graph or DiGraph object.
        """
        if not isinstance(G, (nx.Graph, nx.DiGraph)):
            raise TypeError("Input must be a NetworkX Graph or DiGraph object.")
        self.G = G
        # Private attributes to cache results
        self._network_props = None
        self._node_props = None
        self._spectral_props = None

    def get_network_properties(self) -> pd.DataFrame:
        """Computes and returns global properties of the network."""
        if self._network_props is None:
            self._network_props = network_properties.compute_network_properties(self.G)
        return self._network_props

    def get_node_properties(self) -> pd.DataFrame:
        """Computes and returns properties for each node in the network."""
        if self._node_props is None:
            self._node_props = node_properties.compute_node_properties(self.G)
        return self._node_props

    def get_spectral_properties(self) -> dict:
        """Computes and returns spectral properties of the network."""
        if self.G.is_directed():
            print("Warning: Spectral properties are typically analyzed for undirected graphs.")
        if self._spectral_props is None:
            self._spectral_props = spectral.compute_spectral_properties(self.G)
        return self._spectral_props

    def run_all_analyses(self) -> dict:
        """
        Runs all available analyses and returns a dictionary of results.

        Returns:
            A dictionary containing DataFrames and other results for
            network, node, and spectral properties.
        """
        return {
            'network_properties': self.get_network_properties(),
            'node_properties': self.get_node_properties(),
            'spectral_properties': self.get_spectral_properties()
        }