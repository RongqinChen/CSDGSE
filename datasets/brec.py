import os

import networkx as nx
import numpy as np
import torch_geometric
from torch_geometric.data import InMemoryDataset
from torch_geometric.utils.convert import from_networkx

torch_geometric.seed_everything(2022)


class BRECDataset(InMemoryDataset):
    def __init__(self, subset_index=None, root="data/BREC"):
        self.subset_index = subset_index
        self.root = root
        super().__init__(root)
        self.my_process()

    @property
    def processed_dir(self):
        name = "processed"
        return os.path.join(self.root, self.name, name)

    @property
    def raw_file_names(self):
        return ["brec_v3.npy"]

    @property
    def processed_file_names(self):
        return ["brec_v3.pt"]

    def my_process(self):
        data_list = np.load(self.raw_paths[0], allow_pickle=True)
        data = []
        for idx in self.subset_index if self.subset_index else range(len(data_list)):
            g_bytes = data_list[idx]
            g_networkx = nx.from_graph6_bytes(g_bytes)
            g_data = from_networkx(g_networkx)
            data.append(g_data)

        self._data = data

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        data = self._data[idx]
        return data


def main():
    dataset = BRECDataset()
    print(len(dataset))
    print(dataset[0])


if __name__ == "__main__":
    main()
