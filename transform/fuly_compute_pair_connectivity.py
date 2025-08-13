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

from .compute_pair_connectivity import compute_pair_conn_in_graph
from .norm_multi_hot_embed import norm_multi_hot_embed


class FulyComputePairConnectivity(BaseTransform):

    def __init__(self, max_connectivity, filter_biconn=False, **kwargs) -> None:
        super().__init__()
        self.max_connectivity = max_connectivity
        self.filter_biconn = filter_biconn
        self.MAX_NUM = 2**30 - 1
        self.global_cnt_dict = None
        self.num_graphs_having_r_comp = None
        self.num_graphs_having_conn_larger_than_two = None
        self.min_connectivity = None
        self.max_connectivity = None
        self.num_nodes_list = None
        self.conn_list = None

    def __call__(self, data_list: List[Data], save_dir) -> Data:
        self.load_or_compute(data_list, save_dir)
        self._embed_all(data_list)
        return data_list

    def __init_data__(self):
        self.global_cnt_dict = {
            "Nmin": self.MAX_NUM, "Nmax": 0,
            "Mmin": self.MAX_NUM, "Mmax": 0,
            "NCmin": self.MAX_NUM, "NCmax": 0,
            "NBmin": self.MAX_NUM, "NBmax": 0,
            "NSmin": self.MAX_NUM, "NSmax": 0,
            "NPmin": self.MAX_NUM, "NPmax": 0,
            "NQmin": self.MAX_NUM, "NQmax": 0,
            "NRmin": self.MAX_NUM, "NRmax": 0,
            "Cmin": self.MAX_NUM, "Cmax": 0,
            "Bmin": self.MAX_NUM, "Bmax": 0,
            "Smin": self.MAX_NUM, "Smax": 0,
            "Pmin": self.MAX_NUM, "Pmax": 0,
            "Qmin": self.MAX_NUM, "Qmax": 0,
            "Rmin": self.MAX_NUM, "Rmax": 0,
        }
        self.num_graphs_having_r_comp = 0
        self.num_graphs_having_conn_larger_than_two = 0
        self.min_connectivity = self.MAX_NUM
        self.max_connectivity = 0
        self.num_nodes_list = []
        self.conn_list = []

    def load_or_compute(self, data_list: List[Data], save_dir) -> Data:
        self.__init_data__()
        if os.path.exists(f"{save_dir}/pair_connectivity.npy"):
            self._load_data(save_dir)
        else:
            os.makedirs(save_dir, exist_ok=True)
            with open(f"{save_dir}/computing_conn_log.txt", "w") as logfile:
                self._compute_all(data_list, logfile)
                self._save_data(save_dir)

    def _load_data(self, save_dir):
        conn_all = np.load(f"{save_dir}/pair_connectivity.npy")
        num_nodes_all = np.load(f"{save_dir}/num_nodes.npy")
        num_nodes_square = num_nodes_all**2
        cumsum = np.cumsum(num_nodes_square).tolist()[:-1]
        self.conn_list = np.split(conn_all, cumsum)

        for conn, square in zip(self.conn_list, num_nodes_square.tolist()):
            assert conn.shape[0] == square

    def _compute_all(self, data_list: List[Data], logfile):
        self.__init_data__()
        for idx in tqdm(range(len(data_list)), "Computing pair connectivity"):
            data = data_list[idx]
            nx_graph = to_networkx(data)
            sage_graph = SAGE_Graph(nx_graph)
            cnt_dict = {}
            conn = compute_pair_conn_in_graph(sage_graph, cnt_dict)
            self.conn_list.append(conn)
            self.num_nodes_list.append(data.num_nodes)
            self._update_global_cnt_dict(cnt_dict)
            self._log_distri(logfile, idx, cnt_dict, conn)

        self._log_summary(logfile)

    def _embed_all(self, data_list: List[Data]):
        for idx in tqdm(range(len(data_list)), "Embedding connectivity"):
            data = data_list[idx]
            self._embed_one(idx, data)

    def _embed_one(self, gidx: int, data: Data):
        num_nodes = data.num_nodes
        conn = self.conn_list[gidx]
        conn_emb = norm_multi_hot_embed(conn, self.max_connectivity)
        data["pair_x"] = torch.from_numpy(conn_emb)
        loop_idx = torch.arange(num_nodes)
        loop_idx = loop_idx * num_nodes + loop_idx
        data["loop_x"] = data["pair_x"][loop_idx, :]
        data["loop_idx"] = loop_idx

        if "pair_index" not in data:
            full_mat = torch.ones((num_nodes, num_nodes), dtype=torch.short)
            full_index = full_mat.nonzero(as_tuple=False).t()
            data["pair_index"] = full_index

        self.conn_list[gidx] = None

    def _log_distri(self, logfile, idx, cnt_dict, conn):
        print("idx:", idx, file=logfile)
        cnt_dict = {
            key: val
            for key, val in cnt_dict.items()
            if ("min" in key and val < self.MAX_NUM)
            or ("max" in key and val > 0)
            or (0 < val < self.MAX_NUM)
        }
        print(cnt_dict, file=logfile)
        distri = self._compute_distribution(conn.tolist())
        if len(distri) > 0:
            self.min_connectivity = min(self.min_connectivity, min(distri))
            self.max_connectivity = max(self.max_connectivity, max(distri))
            print(f"min conn: {min(distri)}, max conn: {max(distri)}, distri: {distri}", file=logfile)
            if max(distri) > 2:
                self.num_graphs_having_conn_larger_than_two += 1
        else:
            print("conn: None", file=logfile)

    def _save_data(self, save_dir):
        conn_all = np.concatenate(self.conn_list)
        num_nodes_all = np.array(self.num_nodes_list)
        np.save(f"{save_dir}/pair_connectivity.npy", conn_all)
        np.save(f"{save_dir}/num_nodes.npy", num_nodes_all)

    def _log_summary(self, logfile):
        print("min_conn:", self.min_connectivity, file=logfile)
        print("max_conn:", self.max_connectivity, file=logfile)
        global_cnt_dict = {
            key: val
            for key, val in self.global_cnt_dict.items()
            if ("min" in key and val < self.MAX_NUM)
            or ("max" in key and val > 0)
            or (0 < val < self.MAX_NUM)
        }
        print(global_cnt_dict, file=logfile)
        print("num_graphs_having_r_comp:", self.num_graphs_having_r_comp, file=logfile)
        print("num_graphs_having_conn_larger_than_two:", self.num_graphs_having_conn_larger_than_two, file=logfile)
        print("=" * 18, file=logfile)

    def _compute_distribution(self, values):
        cnt = dict(Counter(values))
        cnt = dict(sorted(cnt.items()))
        return cnt

    def _update_global_cnt_dict(self, cnt_dict):
        global_cnt_dict = self.global_cnt_dict
        global_cnt_dict["Nmin"] = min(global_cnt_dict["Nmin"], cnt_dict["N"])
        global_cnt_dict["Nmax"] = max(global_cnt_dict["Nmax"], cnt_dict["N"])
        global_cnt_dict["Mmin"] = min(global_cnt_dict["Mmin"], cnt_dict["M"])
        global_cnt_dict["Mmax"] = max(global_cnt_dict["Mmax"], cnt_dict["M"])
        global_cnt_dict["NCmin"] = min(global_cnt_dict["NCmin"], cnt_dict["NC"])
        global_cnt_dict["NCmax"] = max(global_cnt_dict["NCmax"], cnt_dict["NC"])
        global_cnt_dict["NBmin"] = min(global_cnt_dict["NBmin"], cnt_dict["NB"])
        global_cnt_dict["NBmax"] = max(global_cnt_dict["NBmax"], cnt_dict["NB"])
        global_cnt_dict["NSmin"] = min(global_cnt_dict["NSmin"], cnt_dict["NS"])
        global_cnt_dict["NSmax"] = max(global_cnt_dict["NSmax"], cnt_dict["NS"])
        global_cnt_dict["NPmin"] = min(global_cnt_dict["NPmin"], cnt_dict["NP"])
        global_cnt_dict["NPmax"] = max(global_cnt_dict["NPmax"], cnt_dict["NP"])
        global_cnt_dict["NQmin"] = min(global_cnt_dict["NQmin"], cnt_dict["NQ"])
        global_cnt_dict["NQmax"] = max(global_cnt_dict["NQmax"], cnt_dict["NQ"])
        global_cnt_dict["NRmin"] = min(global_cnt_dict["NRmin"], cnt_dict["NR"])
        global_cnt_dict["NRmax"] = max(global_cnt_dict["NRmax"], cnt_dict["NR"])
        global_cnt_dict["Cmin"] = min(global_cnt_dict["Cmin"], cnt_dict["Cmin"])
        global_cnt_dict["Cmax"] = max(global_cnt_dict["Cmax"], cnt_dict["Cmax"])
        global_cnt_dict["Bmin"] = min(global_cnt_dict["Bmin"], cnt_dict["Bmin"])
        global_cnt_dict["Bmax"] = max(global_cnt_dict["Bmax"], cnt_dict["Bmax"])
        global_cnt_dict["Smin"] = min(global_cnt_dict["Smin"], cnt_dict["Smin"])
        global_cnt_dict["Smax"] = max(global_cnt_dict["Smax"], cnt_dict["Smax"])
        global_cnt_dict["Pmin"] = min(global_cnt_dict["Pmin"], cnt_dict["Pmin"])
        global_cnt_dict["Pmax"] = max(global_cnt_dict["Pmax"], cnt_dict["Pmax"])
        global_cnt_dict["Qmin"] = min(global_cnt_dict["Qmin"], cnt_dict["Qmin"])
        global_cnt_dict["Qmax"] = max(global_cnt_dict["Qmax"], cnt_dict["Qmax"])
        global_cnt_dict["Rmin"] = min(global_cnt_dict["Rmin"], cnt_dict["Rmin"])
        global_cnt_dict["Rmax"] = max(global_cnt_dict["Rmax"], cnt_dict["Rmax"])
        if cnt_dict["NR"] > 0:
            self.num_graphs_having_r_comp += 1

    def __repr__(self) -> str:
        return "FullConn"
