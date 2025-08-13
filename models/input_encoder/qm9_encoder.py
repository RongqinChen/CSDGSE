from torch import nn
from torch_geometric.data import Data, Batch


class QM9NodeEncoder(nn.Module):
    def __init__(self, hidden_dim, num_types=10, use_pos=True):
        super().__init__()
        self.use_pos = use_pos
        self.z_emb = nn.Embedding(num_types, hidden_dim)
        self.x_lin = nn.Linear(11, hidden_dim)
        if use_pos:
            self.pos_lin = nn.Linear(3, hidden_dim)

    def forward(self, batch: Data | Batch):
        h1 = self.z_emb(batch["z"])
        h2 = self.x_lin(batch.x)
        if self.use_pos:
            h3 = self.pos_lin(batch.pos)
            batch["node_h"] = h1 + h2 + h3
        else:
            batch["node_h"] = h1 + h2
        return batch


class QM9EdgeEncoder(nn.Module):
    def __init__(self, hidden_dim, num_types=4):
        super().__init__()
        self.emb = nn.Embedding(num_types, hidden_dim)

    def forward(self, batch: Data | Batch):
        batch["edge_h"] = self.emb(batch.edge_attr)
        return batch
