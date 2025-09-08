import matplotlib
# Set the backend to 'Agg' BEFORE importing pyplot.
matplotlib.use('Agg')

import networkx as nx
import pymnet as pm
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

def plot_network(G: nx.Graph, title: str = "Network Graph", save_path: str = None, **kwargs):
    """
    Plots a single-layer NetworkX graph.
    ... (code for this function is unchanged) ...
    """
    plt.figure(figsize=kwargs.get('figsize', (8, 8)))
    default_draw_params = {
        'with_labels': True, 'node_color': 'skyblue', 'node_size': 500,
        'edge_color': 'gray', 'font_size': 10  # <-- Corrected typo here
    }
    draw_params = {**default_draw_params, **kwargs}
    nx.draw(G, **draw_params)
    plt.title(title)
    if save_path:
        plt.savefig(save_path, format='png', dpi=300)
        print(f"Network plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_multiplex_network(
    layer_graphs: Dict[str, nx.Graph],
    title: str = "Multiplex Network",
    save_path: str = None,
    layout: str = 'fr'
):
    """
    Constructs and plots a multiplex network using pymnet.
    ... (docstring is unchanged) ...
    """
    # --- 1. Build the pymnet MultiplexNetwork object ---
    mnet = pm.MultiplexNetwork(fullyInterconnected=True)
    all_nodes = sorted(list(set(n for G in layer_graphs.values() for n in G.nodes())))
    
    for layer_name, G in layer_graphs.items():
        for node in all_nodes:
            mnet.add_node(node, layer=layer_name)
        for u, v, data in G.edges(data=True):
            weight = data.get('weight', 1.0)
            mnet[u, v, layer_name, layer_name] = weight

    # --- 2. Plot the network ---
    fig = plt.figure(figsize=(12, 12))
    
    # --- THIS IS THE FIX ---
    # Create an axes object with a 3D projection, as required by pymnet.
    ax = fig.add_subplot(1, 1, 1, projection='3d')

    pm.draw(
        mnet,
        layout=layout,
        ax=ax
    )
    
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path, format='png', dpi=300)
        print(f"Multiplex network plot saved to {save_path}")
    else:
        plt.show()

    plt.close()

