import torch
from torch import nn
from torch_geometric.data import Data, Batch


class DummyNodeEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.encoder = nn.Embedding(num_embeddings=1, embedding_dim=out_dim)

    def forward(self, batch: Data | Batch):
        dummy_x = torch.zeros((batch.num_nodes,), dtype=torch.long, device=batch["edge_index"].device)
        batch["node_h"] = self.encoder(dummy_x)
        return batch


class DummyEdgeEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.encoder = nn.Embedding(num_embeddings=1, embedding_dim=out_dim)

    def forward(self, batch: Data | Batch):
        dummy_x = batch["edge_index"].new_zeros(batch["edge_index"].size(1))
        batch["edge_h"] = self.encoder(dummy_x)
        return batch
