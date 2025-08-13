import torch
import torch_sparse
from torch import nn
from torch_geometric.data import Batch, Data

from utils import cfg
from models.input_encoder import edge_encoder_dict, node_encoder_dict
from models.layer import layer_dict
from models.layer.grit import GRIT_Layer
from models.output_decoder import output_decoder_dict
from models.pooling import sparse_pooling_dict


class GRIT_Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        hidden_dim = cfg.model.hidden_dim
        num_layers = cfg.model.num_layers
        self.init_layer = InitLayer()
        weight_fn = "softmax"
        clamp = 5
        self.layers = nn.ModuleList([GRIT_Layer(
            hidden_dim, cfg.model.attn_heads, clamp,
            cfg.model.attn_drop_prob, cfg.model.drop_prob,
            weight_fn, cfg.model.agg, cfg.model.act_type,
            cfg.model.norm_type, cfg.model.degree_scaler)
            for _ in range(num_layers)
        ])
        self.jump_knowledge = layer_dict["jk"](cfg.model.jk_mode, hidden_dim, num_layers)
        self.graph_pool = sparse_pooling_dict[cfg.model.pooling]()
        self.output_decoder = output_decoder_dict[cfg.model.task_type](hidden_dim, cfg.model.num_tasks)

    def forward(self, batch: Data | Batch):
        batch = self.init_layer(batch)

        x_list = []
        for layer in self.layers:
            batch = layer(batch)
            x_list.append(batch["node_h"])

        batch["node_h"] = self.jump_knowledge(x_list)
        batch = self.graph_pool(batch)
        batch = self.output_decoder(batch)
        return batch

    def alias(self):
        mcfg = cfg.model
        return f"GRIT_L{mcfg.num_layers}D{mcfg.hidden_dim}"


class InitLayer(nn.Module):
    def __init__(self, use_bias=False) -> None:
        super().__init__()
        hidden_dim = cfg.model.hidden_dim
        self.node_encoder = node_encoder_dict[cfg.model.node_encoder](hidden_dim)
        self.edge_encoder = edge_encoder_dict[cfg.model.edge_encoder](hidden_dim)
        self.loop_lin = nn.Linear(cfg.dataset.enc_dim, hidden_dim, use_bias)
        self.pair_lin = nn.Linear(cfg.dataset.enc_dim, hidden_dim, use_bias)

    def forward(self, batch: Data | Batch):
        batch = self.node_encoder(batch)
        batch = self.edge_encoder(batch)
        loop_h = self.loop_lin(batch["loop_x"])
        batch["node_h"] = batch["node_h"] + loop_h

        pair_idx = batch["pair_index"]
        pair_val = self.pair_lin(batch["pair_x"])
        edge_val = batch["edge_h"]
        edge_idx = batch["edge_index"]
        _, pair_h = torch_sparse.coalesce(
            torch.cat([pair_idx, edge_idx], dim=1),
            torch.cat([pair_val, edge_val], dim=0),
            batch.num_nodes, batch.num_nodes, op="add",
        )
        batch["pair_h"] = pair_h
        return batch
