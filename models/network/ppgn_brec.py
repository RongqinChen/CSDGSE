"""
PPGN For BREC dataset
"""
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_adj, to_dense_batch

from models.layer.ppgn_layers import FullyConnected, RegularBlock
from models.output_decoder import output_decoder_dict
from utils import cfg


class DiagOffdiagAvgPooling(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, pair_h):
        # pair_h = batch["dense_pair_h"]  # shape: B, H, N, N
        N = pair_h.shape[-1]
        diag = torch.diagonal(pair_h, dim1=-2, dim2=-1)  # B, H, N
        if N == 1:
            offdiag_avg = torch.zeros_like(diag)
        else:
            offdiag_avg = (torch.sum(pair_h, dim=[-1]) - diag) / (N - 1)

        node_h = torch.cat((diag, offdiag_avg), dim=1)  # B, 2H, N
        node_h = node_h.permute((0, 2, 1)).contiguous()
        return node_h


class PPGN_BREC(nn.Module):
    r"""An implementation of PPGN_BREC.
    Args:
        pe_len (int): the length of positional embedding.
        node_encoder (str): node input encoder.
        edge_encoder (str): edge input encoder.
        hidden_dim (int): hidden_dim
        num_layers (int): the number of layers
        mlp_depth (int): the number of layers in each MLP in RPGN
        norm_type (str, optional): Method of normalization, choose from (Batch, Layer, Instance, GraphSize, Pair).
        drop_prob (float, optional): dropout rate.
        pooling (str): Method of graph pooling: avg or sum.
        jumping_knowledge (str, optional): Method of jumping knowledge, last, concat, or LSTM.
        task_type (str): Task type, graph_classification, graph_regression, node_classification.
    """
    def __init__(self) -> None:
        # node_encoder: str = cfg.model.node_encoder
        # edge_encoder: str = cfg.model.edge_encoder
        hidden_dim: int = cfg.model.hidden_dim
        num_layers: int = cfg.model.num_layers
        mlp_depth: int = cfg.model.mlp_depth
        # norm_type: str = cfg.model.norm_type
        # act_type: str = cfg.model.act_type
        # pooling: str = cfg.model.pooling
        drop_prob: float = cfg.model.drop_prob
        # jumping_knowledge: str = cfg.model.jk_mode
        task_type: str = cfg.model.task_type
        num_tasks: int = cfg.model.num_tasks

        super(PPGN_BREC, self).__init__()
        self.dropout = nn.Dropout(drop_prob)

        # 1st part - input encoding
        input_dim = cfg.dataset.enc_dim

        # 2nd part - aggregation and update
        self.blocks = nn.ModuleList([
            RegularBlock(input_dim if idx == 0 else hidden_dim, hidden_dim, mlp_depth, drop_prob)
            for idx in range(num_layers)
        ])
        self.bn2_layers = nn.ModuleList([
            nn.BatchNorm2d(hidden_dim)
            for _ in range(num_layers)
        ])
        self.fc_layers = nn.ModuleList([
            FullyConnected(2 * hidden_dim, hidden_dim, activation_fn=None)
            for _ in range(num_layers)
        ])

        # 3rd part - readout
        self.dense_pooling = DiagOffdiagAvgPooling()

        # 4th part - output decoding
        self.output_decoder = output_decoder_dict[task_type](hidden_dim, num_tasks)

        # 5th part - reset parameters
        self._reset_parameters()

    def alias(self):
        mcfg = cfg.model
        return f"PPGN_L{mcfg.num_layers}D{mcfg.hidden_dim}"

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

    def forward(self, batch: Batch) -> Batch:
        node_batch = batch["batch"]
        pair_idx = batch["pair_index"]
        pair_x = batch["pair_x"]
        dense_pair_x = to_dense_adj(pair_idx, node_batch, pair_x)
        dense_pair_x = dense_pair_x.permute((0, 3, 1, 2)).contiguous()
        node_h = 0

        for idx in range(cfg.model.num_layers):
            dense_pair_x = self.blocks[idx](dense_pair_x)
            dense_pair_x = self.bn2_layers[idx](dense_pair_x)
            node_x = self.dense_pooling(dense_pair_x)
            node_h = node_h + self.fc_layers[idx](node_x)

        if 'node' in cfg.model.task_type:
            ones = torch.ones(batch.num_nodes).to(node_h.device)
            _, mask = to_dense_batch(ones, batch.batch, )
            node_h = node_h[mask]
            batch["node_h"] = node_h
        elif 'graph' in cfg.model.task_type:
            batch["graph_h"] = node_h.mean(1)

        batch = self.output_decoder(batch)
        return batch
