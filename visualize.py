import os
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from graph import create_complete_graph

OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'complete_facebook_network.png')
SHARED_COLOR = '#c7c7c7'
# Ten distinct colours (tab10 with its grey swapped out so it cannot be confused with SHARED_COLOR)
EGO_PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
               '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#393b79']


def ego_membership(G, ego_nodes):
    """Visual grouping only: map every node to the set of ego users it is directly connected to.

    graph.py links each ego to all of its alters, so every node belongs to at least one ego network.
    """
    membership = {}
    for ego in ego_nodes:
        for node in [ego, *G.neighbors(ego)]:
            membership.setdefault(node, set()).add(ego)
    return membership


def visualize_complete_graph(G, ego_nodes, output_file=OUTPUT_FILE):
    """Draw the full merged graph (every node and edge, no sampling).

    Colour = ego network a user belongs to (grey if adjacent to several egos),
    size = degree, large outlined markers = the 10 ego users.
    """
    ego_nodes = [n for n in ego_nodes if n in G]
    ego_colors = {ego: EGO_PALETTE[i % len(EGO_PALETTE)] for i, ego in enumerate(sorted(ego_nodes))}
    membership = ego_membership(G, ego_nodes)

    pos = nx.spring_layout(G, iterations=50, seed=42)

    fig, ax = plt.subplots(figsize=(14, 14))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#555555', alpha=0.05, width=0.3)

    alters = [n for n in G.nodes() if n not in ego_colors]
    max_deg = max(d for _, d in G.degree())
    alter_sizes = [4 + 60 * (G.degree(n) / max_deg) ** 0.5 for n in alters]
    alter_colors = [ego_colors[next(iter(membership[n]))] if len(membership.get(n, ())) == 1 else SHARED_COLOR
                    for n in alters]
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=alters, node_size=alter_sizes,
                           node_color=alter_colors, alpha=0.75, linewidths=0)

    egos = sorted(ego_colors)
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=egos, node_size=420,
                           node_color=[ego_colors[e] for e in egos], edgecolors='black', linewidths=1.8)
    nx.draw_networkx_labels(G, pos, ax=ax, labels={e: str(e) for e in egos}, font_size=9, font_weight='bold',
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))

    handles = [Line2D([], [], marker='o', ls='', markersize=8, color=ego_colors[e],
                      label=f'Ego {e} network (ego degree {G.degree(e):,})') for e in egos]
    handles.append(Line2D([], [], marker='o', ls='', markersize=8, color=SHARED_COLOR,
                          label='Adjacent to several ego users'))
    handles.append(Line2D([], [], marker='o', ls='', markersize=12, color='white', markeredgecolor='black',
                          markeredgewidth=1.8, label='Ego user (labelled with node ID)'))
    ax.legend(handles=handles, loc='upper left', fontsize=10, frameon=True, framealpha=0.9,
              title='Node colour = ego network', title_fontsize=11)

    ax.set_title('SNAP Facebook ego networks: complete merged graph\n'
                 f'All {G.number_of_nodes():,} nodes and {G.number_of_edges():,} undirected edges (no sampling) · '
                 'node size ∝ √degree · spring layout (seed 42)', fontsize=14)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Figure saved to: {output_file}")
    plt.show()


if __name__ == "__main__":
    G, all_ego_nodes, all_circles, all_features = create_complete_graph()
    visualize_complete_graph(G, all_ego_nodes)

    output_file = "complete_facebook_graph.gpickle"
    nx.write_gpickle(G, output_file)
    print(f"Graph saved to: {output_file}")
