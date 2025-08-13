"""
Efficient High-Order Graph Neural Networks
"""
import torch
from torch import nn
from torch_geometric.data import Batch

from utils import cfg

from .pair_encoding import InitialPairEncoding, IsolatedNodeEncoding
from .block1o_grit import Block1O_GRIT
from .denseblock2o_ppgn import DenseBlock2O_PPGN
from .denseblock3o import DenseBlock3O
from .denseblock4o import DenseBlock4O
from models.output_decoder import output_decoder_dict

block_dict = {
    1: Block1O_GRIT,
    2: DenseBlock2O_PPGN,
    3: DenseBlock3O,
    4: DenseBlock4O
}


class EHOGNNs(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_pair_encoding = InitialPairEncoding()
        self.orders = cfg.ehognns.orders
        self.modules_dict = nn.ModuleDict({
            k: block_dict[k]() for k in self.orders
        })
        self.isolated_node = IsolatedNodeEncoding() if cfg.ehognns.has_isolated_node else None
        self.output_decoder = output_decoder_dict[cfg.model.task_type](cfg.ehognns.hidden_dim, cfg.model.num_tasks)
        self._reset_parameters()

    def _reset_parameters(self):
        def _init_weights(m):
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif hasattr(m, "reset_parameters"):
                m.reset_parameters()

        self.apply(_init_weights)

    def forward(self, batch: Batch):
        batch = self.initial_pair_encoding(batch)
        for order in self.orders:
            batch = self.modules_dict[order](batch)

        component_agg_list = [batch[f"{k}-component_agg"] for k in self.orders]
        if self.isolated_node and batch['num_isolated_nodes'] > 0:
            isolated_node_h = self.isolated_node(batch)['node_h']
            isolated_node_agg = self.pooling(isolated_node_h, batch["isolated_nodes_batch"], batch["num_graphs"])
            component_agg_list.append(isolated_node_agg)

        batch["component_agg"] = torch.stack(component_agg_list, -1).sum(-1)
        return batch
