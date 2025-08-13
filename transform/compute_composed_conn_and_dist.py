import numpy as np
import torch
from sage.all import Graph as SAGE_Graph
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import to_networkx

from .compute_pair_connectivity import compute_pair_conn_in_graph
from .compute_pair_distance import compute_pair_dist_in_graph
from .norm_multi_hot_embed import norm_multi_hot_embed


class ConnectivityAndDistance(BaseTransform):
    def __init__(self, max_connectivity, enc_dim) -> None:
        self.max_connectivity = max_connectivity
        self.max_distance = enc_dim - max_connectivity

    def __call__(self, data: Data):
        nx_graph = to_networkx(data)
        sage_graph = SAGE_Graph(nx_graph)
        conn = compute_pair_conn_in_graph(sage_graph)
        dist = compute_pair_dist_in_graph(sage_graph)
        invert_dist = self.max_distance - dist
        conn = norm_multi_hot_embed(conn, self.max_connectivity)
        dist = norm_multi_hot_embed(invert_dist, self.max_distance)

        pair_x = np.concatenate([conn, dist], 1)
        data["pair_x"] = torch.from_numpy(pair_x)

        num_nodes = data.num_nodes()
        loop_idx = torch.arange(num_nodes)
        loop_idx = loop_idx * num_nodes + loop_idx
        data["loop_x"] = data["pair_x"][loop_idx, :]
        data["loop_idx"] = loop_idx

        if "pair_index" not in data:
            full_mat = torch.ones((num_nodes, num_nodes), dtype=torch.short)
            full_index = full_mat.nonzero(as_tuple=False).t()
            data["pair_index"] = full_index

        return data

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}_{self.max_connectivity}_{self.max_distance}"
