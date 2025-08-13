from typing import List

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from tqdm import tqdm

from .norm_multi_hot_embed import norm_multi_hot_embed
from .fuly_compute_pair_connectivity import FulyComputePairConnectivity
from .fuly_compute_pair_distance import FulyComputePairDistance


class FullConnectivityDistance(BaseTransform):
    def __init__(self, max_connectivity, enc_dim, filter_biconn=False, **kwargs) -> None:
        super().__init__()
        self.max_conn = max_connectivity
        self.max_dist = enc_dim - max_connectivity
        self.filter_biconn = filter_biconn
        self.compute_conn = FulyComputePairConnectivity(max_connectivity, filter_biconn)
        self.compute_dist = FulyComputePairDistance(self.max_dist)

    def __call__(self, data_list: List[Data], save_dir):
        self.compute_conn.load_or_compute(data_list, save_dir)
        self.compute_dist.load_or_compute(data_list, save_dir)

        desc = f'Computing `FullConnDist({self.max_conn}, {self.max_dist})` ...'
        for idx in tqdm(range(len(data_list)), desc):
            data = data_list[idx]
            self._embed_one(idx, data)
        
        return data_list

    def _embed_one(self, gidx: int, data: Data):
        num_nodes = data.num_nodes
        conn = self.compute_conn.conn_list[gidx]
        dist = self.compute_dist.dist_list[gidx]

        invert_dist = self.max_dist - dist
        conn_emb = norm_multi_hot_embed(conn, self.max_conn)
        dist_emb = norm_multi_hot_embed(invert_dist, self.max_dist)
        pair_x = np.concatenate([conn_emb, dist_emb], 1)
        data["pair_x"] = torch.from_numpy(pair_x)

        loop_idx = torch.arange(num_nodes)
        loop_idx = loop_idx * num_nodes + loop_idx
        data["loop_x"] = data["pair_x"][loop_idx, :]
        data["loop_idx"] = loop_idx

        edge_index = data.edge_index
        adj_sparse = torch.sparse_coo_tensor(
            edge_index,
            torch.ones((edge_index.size(1),)),
            (num_nodes, num_nodes),
            dtype=torch.float32,
        )
        adj = adj_sparse.to_dense()
        deg = adj.sum(dim=1, keepdim=True)
        data["log(1+deg)"] = torch.log(1 + deg)

        if "pair_index" not in data:
            full_mat = torch.ones((num_nodes, num_nodes), dtype=torch.short)
            full_index = full_mat.nonzero(as_tuple=False).t()
            data["pair_index"] = full_index

        self.compute_conn.conn_list[gidx] = None
        self.compute_dist.dist_list[gidx] = None

    def __repr__(self) -> str:
        return f"FullConnDist_{self.max_conn}_{self.max_dist}"
