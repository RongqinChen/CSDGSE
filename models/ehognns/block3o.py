from torch import nn
from torch_geometric.data import Batch
import torch
from utils import cfg

from .pair_encoding import HighestOrderPairEncoding, HighOrderPairEncoding
from torch_scatter import scatter


class E3OLayer(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.interaction_mlp = nn.Sequential(
            nn.Linear(2 * cfg.model.hidden_dim, cfg.model.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim),
        )
        self.cat_mlp = nn.Sequential(
            nn.Linear(2 * cfg.model.hidden_dim, cfg.model.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim),
        )

    def forward(self, batch: Batch):
        x = batch["3o_pair_h"]
        idx = batch["3o_interaction_index"]  # (3, number_of_3-interactions)
        interaction = torch.cat([x[idx[0]], x[idx[1]], x[idx[2]]], dim=1)
        interaction = self.interaction_mlp(interaction)

        aggregate_index = batch["aggregate_3o_pair_from_3o_interaction"]  # (number_of_3-interactions,)
        interaction_agg = scatter(interaction, aggregate_index, dim=0, dim_size=999)

        concat_h = torch.cat([x, interaction_agg], dim=1)
        ho_pair_h = self.cat_mlp(concat_h)
        batch["3o_pair_h"] = ho_pair_h + x
        return batch


class E3OBlock(nn.Module):
    def __init__(self, highest_order, num_layers, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if 3 == highest_order:
            self.pair_encoding = HighestOrderPairEncoding(3)
        else:
            self.pair_encoding = HighOrderPairEncoding(3)

        self.e3o_layers = nn.ModuleList([E3OLayer() for _ in range(num_layers)])

    def forward(self, batch: Batch):
        self.pair_encoding(batch)
        for e3o_layer in self.e3o_layers:
            batch = e3o_layer(batch)
        return batch
