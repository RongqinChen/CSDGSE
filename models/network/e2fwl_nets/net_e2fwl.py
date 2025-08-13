import torch
import torch_sparse
from torch import nn
from transform.e2fwl import E2FwlData
from torch_scatter import scatter

from utils import cfg
from models.input_encoder import edge_encoder_dict, node_encoder_dict
from .layer_e2fwl_product import E2FwlProductLayer
from models.output_decoder import output_decoder_dict


class E2FwlNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        hidden_dim = cfg.model.hidden_dim
        num_layers = cfg.model.num_layers
        self.init_layer = InitLayer()
        self.layers = nn.ModuleList([
            E2FwlProductLayer() for _ in range(num_layers)
        ])
        self.pooling = cfg.model.pooling
        output_decoder = output_decoder_dict[cfg.model.task_type]
        self.output_decoder = output_decoder(hidden_dim * 2, cfg.model.num_tasks)
        self._reset_parameters()

    def _reset_parameters(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif hasattr(m, "reset_parameters"):
                m.reset_parameters()

        self.apply(_init_weights)

    def forward(self, batch: E2FwlData):
        batch = self.init_layer(batch)
        for layer in self.layers:
            batch = layer(batch)

        pair_h = batch["pair_h"]
        agg1 = scatter(pair_h, batch.pair_x_batch, dim=0, dim_size=batch.num_graphs)
        loop_idx = batch["loop_idx"]
        agg2 = scatter(pair_h[loop_idx], batch.batch, dim=0, dim_size=batch.num_graphs)
        agg1 = agg1 - agg2

        graph_node_sizes = torch.diff(batch.ptr).view((-1, 1))
        if self.pooling in {"avg", "mean"}:
            graph_pair_sizes = torch.diff(batch.pair_x_ptr).view((-1, 1))
            diff_sizes = (graph_pair_sizes - graph_node_sizes)
            diff_sizes = torch.clip(diff_sizes, min=1)
            agg1 = agg1 / diff_sizes
            agg2 = agg2 / graph_node_sizes
        elif self.pooling == 'sum_avg':
            agg1 = agg1 / graph_node_sizes

        batch["graph_h"] = torch.cat((agg1, agg2), dim=-1)
        batch = self.output_decoder(batch)
        return batch


class InitLayer(nn.Module):
    def __init__(self, use_bias=True) -> None:
        super().__init__()
        hidden_dim = cfg.model.hidden_dim
        node_encoder = node_encoder_dict[cfg.model.node_encoder]
        edge_encoder = edge_encoder_dict[cfg.model.edge_encoder]
        self.node_encoder = node_encoder(hidden_dim, **cfg.model.node_encoder_args)
        self.edge_encoder = edge_encoder(hidden_dim)
        self.loop_lin = nn.Linear(cfg.dataset.enc_dim, hidden_dim, use_bias)
        self.pair_lin = nn.Linear(cfg.dataset.enc_dim, hidden_dim, use_bias)
        if cfg.model.use_pair_pos:
            self.l_pos_lin = nn.Linear(3, hidden_dim)
            self.r_pos_lin = nn.Linear(3, hidden_dim)

    def forward(self, batch: E2FwlData):
        pair_idx = batch["pair_index"]
        pair_val = self.pair_lin(batch["pair_x"])

        if cfg.model.use_pair_pos:
            lpos = self.l_pos_lin(batch["pos"])[pair_idx[0]]
            rpos = self.r_pos_lin(batch["pos"])[pair_idx[1]]
            pair_val = pair_val + lpos + rpos

        edge_idx = batch["edge_index"]
        edge_val = self.edge_encoder(batch)["edge_h"]

        node_h = self.node_encoder(batch)["node_h"]
        loop_h = self.loop_lin(batch["loop_x"])
        loop_h = loop_h + node_h

        node_range = torch.arange(batch.num_nodes, device=pair_idx.device)
        loop_index = torch.stack([node_range, node_range])

        _, pair_h = torch_sparse.coalesce(
            torch.cat([pair_idx, edge_idx, loop_index], dim=1),
            torch.cat([pair_val, edge_val, loop_h], dim=0),
            batch.num_nodes, batch.num_nodes, op="add",
        )
        batch["pair_h"] = pair_h
        return batch
