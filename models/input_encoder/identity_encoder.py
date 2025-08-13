from torch import nn
from torch_geometric.data import Data, Batch

from utils import cfg


class IdentityNodeEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()

    def forward(self, batch: Data | Batch):
        batch["node_h"] = batch.x
        return batch


class IdentityEdgeEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()

    def forward(self, batch: Data | Batch):
        batch["edge_h"] = batch.edge_attr
        return batch


class IdentityPEEncoder(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        return x
