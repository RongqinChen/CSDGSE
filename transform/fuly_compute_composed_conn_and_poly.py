from typing import List

import torch
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from tqdm import tqdm

from .norm_multi_hot_embed import norm_multi_hot_embed
from .fuly_compute_pair_connectivity import FulyComputePairConnectivity
from .compute_polynomial import poly_method_dict


class FullConnectivityPolynomial(BaseTransform):
    def __init__(self, max_connectivity, poly_method, enc_dim, **kwargs) -> None:
        super().__init__()
        assert enc_dim % 2 == 0
        self.max_conn = max_connectivity
        if max_connectivity * 2 < enc_dim:
            self.poly_dim = enc_dim // 2
        else:
            self.poly_dim = enc_dim - max_connectivity

        self.compute_conn = FulyComputePairConnectivity(max_connectivity)
        self._poly_method_name = str.upper(poly_method)
        self.poly_method = poly_method_dict[poly_method]

    def __call__(self, data_list: List[Data], save_dir):
        self.compute_conn.load_or_compute(data_list, save_dir)
        poly_name = self._poly_method_name
        desc = f'Computing `FullConn{poly_name}({self.max_conn}, {self.poly_dim})` ...'
        for idx in tqdm(range(len(data_list)), desc):
            data = data_list[idx]
            self._embed_one(idx, data)

        return data_list

    def _embed_one(self, gidx: int, data: Data):
        num_nodes = data.num_nodes
        conn = self.compute_conn.conn_list[gidx]
        conn_emb = norm_multi_hot_embed(conn, self.max_conn)
        conn_emb = torch.from_numpy(conn_emb)

        if self.poly_dim > self.max_conn:
            repeat = (self.poly_dim + self.max_conn - 1) // self.max_conn
            conn_emb = conn_emb.repeat((1, repeat))
            if conn_emb.shape[1] < self.poly_dim:
                raise ValueError("error conn_emb")
            elif conn_emb.shape[1] > self.poly_dim:
                conn_emb = conn_emb[:, :self.poly_dim]

        # compute row-normalized matrix
        edge_index = data.edge_index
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
        data["pair_x"] = torch.cat([conn_emb, poly], 1)

        loop_idx = torch.arange(num_nodes)
        loop_idx = loop_idx * num_nodes + loop_idx
        data["loop_x"] = data["pair_x"][loop_idx, :]
        data["loop_idx"] = loop_idx

        if "pair_index" not in data:
            full_mat = torch.ones((data.num_nodes, data.num_nodes), dtype=torch.short)
            full_index = full_mat.nonzero(as_tuple=False).t()
            data["pair_index"] = full_index

        self.compute_conn.conn_list[gidx] = None

    def __repr__(self) -> str:
        poly_name = self._poly_method_name
        return f"FullConn{poly_name}_{self.max_conn}_{self.max_dist}"
