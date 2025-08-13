from torch import nn
from torch_geometric.data import Data, Batch

from utils import cfg


class LinearNodeEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.encoder = nn.Linear(cfg.dataset.node_attr_dim, out_dim)

    def forward(self, batch: Data | Batch):
        batch["node_h"] = self.encoder(batch.x)
        return batch


class LinearEdgeEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.encoder = nn.Linear(cfg.dataset.edge_attr_dim, out_dim)

    def forward(self, batch: Data | Batch):
        batch["edge_h"] = self.encoder(batch.edge_attr)
        return batch
