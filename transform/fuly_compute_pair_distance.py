import os
from collections import Counter
from typing import List

import numpy as np
import torch
from sage.all import Graph as SAGE_Graph
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import to_networkx
from tqdm import tqdm

from .compute_pair_distance import compute_pair_dist_in_graph
from .norm_multi_hot_embed import norm_multi_hot_embed


class FulyComputePairDistance(BaseTransform):

    def __init__(self, max_distance, **kwargs) -> None:
        super().__init__()
        self.max_distance = max_distance
        self.MAX_NUM = 2**30 - 1
        self.real_max_distance = None
        self.dist_list = None
        self.num_nodes_list = None

    def __call__(self, data_list: List[Data], save_dir) -> Data:
        self.load_or_compute(data_list, save_dir)
        self._embed_all(data_list)
        return data_list

    def load_or_compute(self, data_list: List[Data], save_dir) -> Data:
        self.real_max_distance = 0
        self.dist_list = []
        self.num_nodes_list = []
        if os.path.exists(f"{save_dir}/pair_distance.npy"):
            self._load_data(save_dir)
        else:
            os.makedirs(save_dir, exist_ok=True)
            with open(f"{save_dir}/computing_dist_log.txt", "w") as logfile:
                self._compute_all(data_list, logfile)
                self._save_data(save_dir)

    def _load_data(self, save_dir):
        dist_all = np.load(f"{save_dir}/pair_distance.npy")
        num_nodes_all = np.load(f"{save_dir}/num_nodes.npy")
        num_pairs_all = num_nodes_all**2
        cumsum = np.cumsum(num_pairs_all).tolist()[:-1]
        self.dist_list = np.split(dist_all, cumsum)

        for dist, square in zip(self.dist_list, num_pairs_all.tolist()):
            assert dist.shape[0] == square

    def _compute_all(self, data_list: List[Data], logfile):
        for idx in tqdm(range(len(data_list)), "Computing pair distance"):
            data = data_list[idx]
            nx_graph = to_networkx(data)
            sage_graph = SAGE_Graph(nx_graph)
            dist = compute_pair_dist_in_graph(sage_graph)
            self.dist_list.append(dist)
            self.num_nodes_list.append(data.num_nodes)
            self._log_distri(logfile, idx, dist)

        self._log_summary(logfile)

    def _embed_all(self, data_list: List[Data]):
        for idx in tqdm(range(len(data_list)), "Embedding distance"):
            data = data_list[idx]
            self._embed_one(idx, data)

    def _embed_one(self, gidx: int, data: Data):
        num_nodes = data.num_nodes
        dist = self.dist_list[gidx]
        invert_dist = self.max_distance - dist
        dist_emb = norm_multi_hot_embed(invert_dist, self.max_distance)
        data["pair_x"] = torch.from_numpy(dist_emb)
        loop_idx = torch.arange(num_nodes)
        loop_idx = loop_idx * num_nodes + loop_idx
        data["loop_x"] = data["pair_x"][loop_idx, :]
        data["loop_idx"] = loop_idx

        if "pair_index" not in data:
            full_mat = torch.ones((num_nodes, num_nodes), dtype=torch.short)
            full_index = full_mat.nonzero(as_tuple=False).t()
            data["pair_index"] = full_index

        self.dist_list[gidx] = None

    def _log_distri(self, logfile, idx, dist):
        print("idx:", idx, file=logfile)
        distri = self._compute_distribution(dist.tolist())
        if len(distri) > 0:
            self.real_max_distance = max(self.real_max_distance, max(distri))
            print("distance:", min(distri), max(distri), distri, file=logfile)
        else:
            print("distance: None", file=logfile)

    def _save_data(self, save_dir):
        dist_all = np.concatenate(self.dist_list)
        num_nodes_all = np.array(self.num_nodes_list)
        np.save(f"{save_dir}/pair_distance.npy", dist_all)
        np.save(f"{save_dir}/num_nodes.npy", num_nodes_all)

    def _log_summary(self, logfile):
        print("max_distance:", self.real_max_distance, file=logfile)
        print("=" * 18, file=logfile)

    def _compute_distribution(self, values):
        cnt = dict(Counter(values))
        cnt = dict(sorted(cnt.items()))
        return cnt

    def __repr__(self) -> str:
        return "FullDist"
