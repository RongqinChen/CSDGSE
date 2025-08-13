import torch
from torch_geometric.data import Data, Batch


class NoneEncoder(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, batch: Data | Batch):
        return batch
