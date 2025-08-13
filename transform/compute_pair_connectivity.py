from itertools import combinations, permutations
from typing import List

import networkx as nx
import numpy as np
from networkx import Graph as NX_Graph
from sage.all import Graph as SAGE_Graph
from sage.graphs.connectivity import blocks_and_cuts_tree, spqr_tree


def compute_pair_conn_in_spqr_comp(label, spqr_comp: SAGE_Graph, pair_conn_mat):
    nodes = spqr_comp.vertices()
    edges = spqr_comp.edges()
    if label == "S":
        for u, v in permutations(nodes, 2):
            pair_conn_mat[u, v] += 2
        for edge in edges:
            if edge[2] is not None and 'new' in edge[2]:
                v, u = edge[0], edge[1]
                pair_conn_mat[v, u] -= 1

    elif label == "P" or label == "Q":
        assert len(nodes) == 2
        pair_conn_mat[nodes[0], nodes[1]] += 1
        pair_conn_mat[nodes[1], nodes[0]] += 1

    elif label == "R":
        for edge in edges:
            if edge[2] is not None and 'new' in edge[2]:
                v, u = edge[0], edge[1]
                pair_conn_mat[v, u] -= 1
    
        edges = [(edge[0], edge[1]) for edge in edges]
        nxg = NX_Graph()
        nxg.add_edges_from(edges)
        ret_dict = nx.connectivity.all_pairs_node_connectivity(nxg)
        for u, v_conn in ret_dict.items():
            for v, conn in v_conn.items():
                pair_conn_mat[u, v] += conn
                # pair_conn_mat[v, u] += conn


def compute_pair_conn_in_block_comp(block_comp: SAGE_Graph, pair_conn_mat, cnt_dict):
    a_spqr_tree = spqr_tree(block_comp)
    for label, spqr_comp in a_spqr_tree.vertices():
        compute_pair_conn_in_spqr_comp(label, spqr_comp, pair_conn_mat)

    if cnt_dict is not None:
        for label, spqr_comp in a_spqr_tree.vertices():
            cnt_dict[f"N{label}"] += 1
            size = len(spqr_comp.vertices())
            cnt_dict[f"{label}max"] = max(cnt_dict[f"{label}max"], size)
            cnt_dict[f"{label}min"] = min(cnt_dict[f"{label}min"], size)

    block_nodes = block_comp.vertices()
    for u, v in combinations(block_nodes, 2):
        pair_conn_mat[u, v] = max(pair_conn_mat[u, v], 2)
        pair_conn_mat[v, u] = pair_conn_mat[u, v]


def compute_pair_conn_in_component(component: SAGE_Graph, pair_conn_mat, cnt_dict):
    bc_tree = blocks_and_cuts_tree(component)
    # label, nodes = bc_tree.vertices()[0]
    block_comp_list = [
        component.subgraph(bc[1])
        for bc in bc_tree.vertices()
        if bc[0] == "B" and len(bc[1]) > 2  # block could be a trivial edge graph
    ]
    for block_comp in block_comp_list:
        compute_pair_conn_in_block_comp(block_comp, pair_conn_mat, cnt_dict)

    if cnt_dict is not None:
        cnt_dict["NB"] += len(block_comp_list)
        block_sizes = [len(block.vertices()) for block in block_comp_list]
        cnt_dict["Bmin"] = min([cnt_dict["Bmin"]] + block_sizes)
        cnt_dict["Bmax"] = max([cnt_dict["Bmax"]] + block_sizes)

    comp_nodes = component.vertices()
    for u, v in combinations(comp_nodes, 2):
        pair_conn_mat[u, v] = max(pair_conn_mat[u, v], 1)
        pair_conn_mat[v, u] = pair_conn_mat[u, v]


def compute_pair_conn_in_graph(sage_graph: SAGE_Graph, cnt_dict: dict = None):
    num_nodes = sage_graph.num_verts()
    num_edges = sage_graph.num_edges()
    MAX_NUM = 2**30 - 1

    if cnt_dict is not None:
        cnt_dict.update(
            {
                "N": num_nodes, "M": num_edges,
                "NC": 0, "NB": 0, "NS": 0, "NP": 0, "NQ": 0, "NR": 0,
                "Cmin": MAX_NUM, "Cmax": 0,
                "Bmin": MAX_NUM, "Bmax": 0,
                "Smin": MAX_NUM, "Smax": 0,
                "Pmin": MAX_NUM, "Qmax": 0,
                "Qmin": MAX_NUM, "Pmax": 0,
                "Rmin": MAX_NUM, "Rmax": 0,
            }
        )

    pair_conn_mat = np.zeros((num_nodes, num_nodes), dtype=int)

    # Split all connected components in the graph.
    nodes_list: List[List[int]] = sage_graph.connected_components(sort=False)
    component_list = [sage_graph.subgraph(nodes) for nodes in nodes_list]
    if cnt_dict is not None:
        cnt_dict["NC"] = len(component_list)
        component_sizes = [len(component.vertices()) for component in component_list]
        cnt_dict["Cmin"] = min(component_sizes)
        cnt_dict["Cmax"] = max(component_sizes)

    # Compute pair connectivity for each connected component.
    for component in component_list:
        compute_pair_conn_in_component(component, pair_conn_mat, cnt_dict)

    # Set self-loop connectivity for each node
    for v in range(num_nodes):
        pair_conn_mat[v, v] = 1
        pair_conn_mat[v, v] = pair_conn_mat[v, :].max()

    pair_conn = pair_conn_mat.flatten()
    return pair_conn


def test1():
    nx_graph = NX_Graph()
    nx_graph.add_edges_from([
        (0, 1), (0, 8), (0, 11),
        (1, 2), (1, 9), (1, 10), (1, 0),
        (2, 3), (2, 9), (2, 10), (2, 1),
        (3, 2), (3, 11), (3, 5),
        (4, 5), (4, 8), (4, 12), (4, 13),
        (5, 3), (5, 4), (5, 12), (5, 13),
        (6, 14), (6, 7),
        (7, 6),
        (8, 4), (8, 0), (8, 9),
        (9, 1), (9, 2), (9, 8),
        (10, 1), (10, 2), (10, 11),
        (12, 4), (12, 5), (12, 13),
        (13, 4), (13, 14),
        (14, 13), (14, 6)
    ])
    sage_graph = SAGE_Graph(nx_graph)
    cnt_dict = {}
    pair_conn = compute_pair_conn_in_graph(sage_graph, cnt_dict)
    for idx in range(nx_graph.number_of_nodes()):
        print(f"{idx:02d}: ", end='')
        for jdx in range(idx+1):
            print(f"{jdx:02d}={pair_conn[idx*nx_graph.number_of_nodes()+jdx]}", end='  ')
        print()

def test2():
    nx_graph = NX_Graph()
    nx_graph.add_edges_from([
        (0, 1), (0, 2), 
        (1, 4),
        (2, 3), (2, 4),
        (3, 5), (4, 5),
    ])
    sage_graph = SAGE_Graph(nx_graph)
    cnt_dict = {}
    pair_conn = compute_pair_conn_in_graph(sage_graph, cnt_dict)
    for idx in range(nx_graph.number_of_nodes()):
        print(f"{idx:02d}: ", end='')
        for jdx in range(idx+1):
            print(f"{jdx:02d}={pair_conn[idx*nx_graph.number_of_nodes()+jdx]}", end='  ')
        print()

if __name__ == "__main__":
    test2()
