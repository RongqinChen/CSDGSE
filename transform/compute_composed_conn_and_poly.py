import torch
from sage.all import Graph as SAGE_Graph
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import to_networkx

from .norm_multi_hot_embed import norm_multi_hot_embed
from .compute_pair_connectivity import compute_pair_conn_in_graph
from .compute_polynomial import poly_method_dict


class ConnectivityAndPolynomial(BaseTransform):
    def __init__(self, max_connectivity, poly_method, enc_dim) -> None:
        assert enc_dim % 2 == 0
        self.max_conn = max_connectivity
        self.poly_dim = enc_dim // 2
        self._poly_method_name = poly_method
        self.poly_method = poly_method_dict[poly_method]

    def __call__(self, data: Data):
        nx_graph = to_networkx(data)
        sage_graph = SAGE_Graph(nx_graph)
        conn = compute_pair_conn_in_graph(sage_graph)
        conn = norm_multi_hot_embed(conn, self.max_conn)
        conn = torch.from_numpy(conn)
        
        repeat = (self.poly_dim + self.max_conn - 1) // self.max_conn
        conn = conn.repeat((1, repeat))
        if conn.shape[1] < self.poly_dim:
            raise ValueError("error conn")
        elif conn.shape[1] > self.poly_dim:
            conn = conn[:, -self.poly_dim:]

        edge_index = data.edge_index
        num_nodes = data.num_nodes
        # compute row-normalized matrix
        adj_sparse = torch.sparse_coo_tensor(
            edge_index,
            torch.ones((edge_index.size(1),)),
            (num_nodes, num_nodes),
            dtype=torch.float32,
        )
        adj = adj_sparse.to_dense()
        deg = adj.sum(dim=1, keepdim=True)
        deg_inv = 1.0 / deg
        deg_inv[deg_inv == float("inf")] = 0.0
        norm_adj = deg_inv * adj
        data["log(1+deg)"] = torch.log(1 + deg)
        poly = self.poly_method(norm_adj, self.poly_dim)
        poly = poly.flatten(0, 1)

        pair_x = torch.cat((conn, poly), dim=1)
        data["pair_x"] = pair_x
        node_range = torch.arange(num_nodes)
        loop_idx = node_range * num_nodes + node_range
        data["loop_idx"] = loop_idx
        data["loop_x"] = pair_x[loop_idx, :]

        if "pair_index" not in data:
            full_mat = torch.ones((num_nodes, num_nodes), dtype=torch.short)
            full_index = full_mat.nonzero(as_tuple=False).t()
            data["pair_index"] = full_index
        return data

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}_{self.max_conn}_{self.poly_method}_{self.poly_dim}"
