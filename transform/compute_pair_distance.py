import numpy as np
from sage.all import Graph as SAGE_Graph
from sage.graphs.distances_all_pairs import floyd_warshall


def compute_pair_dist_in_graph(sage_graph: SAGE_Graph):
    num_nodes = sage_graph.num_verts()
    pair_dist_mat = np.ones((num_nodes, num_nodes), dtype=int) * 65535

    ret_dict = floyd_warshall(sage_graph, paths=False, distances=True)
    for u, v_dist in ret_dict.items():
        for v, dist in v_dist.items():
            pair_dist_mat[u, v] = dist
            pair_dist_mat[v, u] = pair_dist_mat[u, v]

    pair_dist_flat = pair_dist_mat.flatten()
    return pair_dist_flat
