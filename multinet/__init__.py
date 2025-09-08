# -----------------------------
# This is the top-level __init__.py for your package.
# It defines the public API, making it easy to access important functions.

__version__ = "0.1.1"

# "Promote" key functions from your submodules to the top level.
# This allows you to import them like: from my_package import velocity
# instead of the longer: from my_package.physics.mechanics import velocity

from .network import ( 
    build_graph_from_adjacency,
    build_graph_from_edgelist,
    build_threshold_network,
    build_mst_network,
    build_digraph_from_adjacency,
    build_digraph_from_edgelist,
    convert_to_unweighted,
    build_er_random_network 
    )
from .multiplex import (
    compute_multiplex_optimized, 
    create_multi_adjacency_matrices,
    get_graph_for_multilink
)

from .multiplexanalysis import (
    compute_multidegree,
    compute_multistrength,
    calculate_average_overlapping_degree,
    calculate_multilink_uniqueness,
    compute_multilink_matrix
)

from .analysis import (
    compute_network_properties,
    compute_node_properties,
    add_sector_attributes,
    calculate_sector_connectivity,
    run_null_model_benchmark,
    run_node_perturbation_analysis,
    compute_core_periphery_properties,
    detect_communities
)

from .spectral import (
    compute_laplacian_matrix,
    compute_spectral_entropy,
    compute_spectral_properties,
    compute_principal_component_analysis
)

from .correlation import (
    calculate_rmt_eigenvalue_bounds,
    generate_shuffled_correlation_matrix,
    generate_wishart_correlation_matrix,
    analyze_correlation_with_rmt
)

from .dynamic import (calculate_jaccard_similarity)

# Import key classes from submodules to make them directly accessible
from .analysis.analyzer import NetworkAnalyzer
from .multiplexanalysis.analyzer import MultiplexAnalyzer
from .workflow import SystemAnalyzer

from .utils import multilink_vector_to_int
from .comparison import compare_network_analyses

from .visualize import plot_network, plot_multiplex_network
print("Complex Analysis Toolkit initialized.")

