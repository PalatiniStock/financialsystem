import pandas as pd
from . import multiplex_properties, node_properties

class MultiplexAnalyzer:
    """
    A class for analyzing multiplex network structures.

    This class takes multiplex adjacency matrices as input and provides methods
    to compute various multiplex-specific properties at both the node and
    network level.
    """
    def __init__(self, multi_adj: pd.DataFrame, multi_adj_wt: pd.DataFrame = None):
        """
        Initializes the MultiplexAnalyzer.

        Args:
            multi_adj: The binary (unweighted) multiplex adjacency DataFrame.
            multi_adj_wt: The weighted multiplex adjacency DataFrame (optional).
        """
        self.multi_adj = multi_adj
        self.multi_adj_wt = multi_adj_wt
        # Private attributes to cache results
        self._multidegree = None
        self._multistrength = None
        self._overlap = None
        self._uniqueness = None

    def get_multidegree(self) -> pd.DataFrame:
        """Computes the degree of each node for each multilink."""
        if self._multidegree is None:
            self._multidegree = node_properties.compute_multidegree(self.multi_adj)
        return self._multidegree

    def get_multistrength(self) -> pd.DataFrame:
        """Computes the strength of each node for each multilink."""
        if self.multi_adj_wt is None:
            raise ValueError("Weighted adjacency matrix (multi_adj_wt) is required to compute multistrength.")
        if self._multistrength is None:
            self._multistrength = node_properties.compute_multistrength(self.multi_adj_wt)
        return self._multistrength

    def get_average_overlap(self) -> pd.DataFrame:
        """Computes the average overlapping degree for the multiplex network."""
        if self._overlap is None:
            self._overlap = multiplex_properties.calculate_average_overlapping_degree(self.multi_adj)
        return self._overlap

    def get_uniqueness(self) -> pd.DataFrame:
        """Computes the uniqueness ratio for each multilink configuration."""
        if self._uniqueness is None:
            self._uniqueness = multiplex_properties.calculate_multilink_uniqueness(self.multi_adj)
        return self._uniqueness