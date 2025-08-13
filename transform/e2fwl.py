from itertools import permutations
from typing import List

import torch
from sage.all import Graph as SAGE_Graph
from sage.graphs.connectivity import blocks_and_cuts_tree
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import to_networkx


class E2FwlData(Data):
    def __init__(self, x=None, edge_index=None, edge_attr=None, y=None, pos=None, time=None, **kwargs):
        super().__init__(x, edge_index, edge_attr, y, pos, time, **kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        if "pair_index" == key:
            return self.num_nodes
        if "conn_triple" == key:
            return self.num_nodes**2
        if "loop_idx" == key:
            return self.num_nodes**2
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if "pair_index" == key:
            return 1
        if "conn_triple" == key:
            return 1
        if "loop_idx" == key:
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)


class E2FwlDataTransform(BaseTransform):
    def __init__(self, **kwargs):
        pass

    def forward(self, data: Data):
        conn_triple = compute_conn_triple(data)
        conn_triple = torch.tensor(conn_triple).t().contiguous()
        store_dict = data.__dict__["_store"]
        store_dict.update({"conn_triple": conn_triple})
        e2fwl_data = E2FwlData(**store_dict)
        return e2fwl_data


def compute_conn_triple(data: Data) -> Tensor:
    num_nodes = data.num_nodes
    sage_graph = SAGE_Graph(to_networkx(data))
    bcnodes_list = biconnected_components_decomposition(sage_graph)

    # conn, lconn, rconn = circle_triple
    # conn = Index(a, b); lconn = Index(a, c); rconn = Index(c, b); a != b != c
    circle_node_triple_list = [
        list(permutations(bcnodes, 3)) for bcnodes in bcnodes_list
    ]
    circle_node_triple = sum(circle_node_triple_list, [])
    circle_triple = [
        (a * num_nodes + b, a * num_nodes + c, c * num_nodes + b)
        for a, c, b in circle_node_triple
    ]

    # conn, loop, conn = conn2_triple
    # conn = Index(a, b); loop = Index(a, a); conn = Index(a, b); a != b
    conn2_triple = [
        (a * num_nodes + b, a * num_nodes + a, a * num_nodes + b)
        for a, b in permutations(range(num_nodes), 2)
    ]

    # loop, conn, conn = back_triple
    # loop = Index(a, a); conn = Index(a, b); conn = Index(b, a); a != b
    back_triple = [
        (a * num_nodes + a, a * num_nodes + b, b * num_nodes + a)
        for a, b in permutations(range(num_nodes), 2)
    ]

    # double self-loops
    double_loop_triple = [
        (a * num_nodes + a, a * num_nodes + a, a * num_nodes + a)
        for a in range(num_nodes)
    ]

    conn_triple = circle_triple + conn2_triple + back_triple + double_loop_triple
    conn_triple = list(sorted(conn_triple))
    return conn_triple


def biconnected_components_decomposition(sage_graph) -> List[List[int]]:
    # num_nodes = sage_graph.num_verts()
    # Step 1: Split all connected components in the graph.
    nodes_list: List[List[int]] = sage_graph.connected_components(sort=False)
    component_list = [sage_graph.subgraph(nodes) for nodes in nodes_list]

    # Step 2: Construct a Block-cut tree for each connected component
    bctree_list = [blocks_and_cuts_tree(component) for component in component_list]
    # bctree.vertices()[0] = ('B', [nodes...])

    # Step 3: Split all biconnected components of size at least 3 for each connected component
    bcnodes_list = [
        bcnode[1]
        for bctree in bctree_list
        for bcnode in bctree.vertices()
        if bcnode[0] == "B" and len(bcnode[1]) > 2
    ]
    return bcnodes_list
