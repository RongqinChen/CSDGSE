import torch
from torch import nn
from torch_geometric.data import Batch
from utils import cfg
from torch_geometric.utils import to_dense_adj

from .pair_encoding import HighestOrderPairEncoding, HighOrderPairEncoding
from .pooling import pooling_dict


class MlpBlock(nn.Module):
    """
    Block of MLP layers with activation function after each (1x1 conv layers).
    """

    def __init__(self, in_channels, out_channels, mlp_depth, drop_prob=0.0, activation_fn=nn.functional.relu):
        super().__init__()
        self.activation = activation_fn
        self.dropout = nn.Dropout(drop_prob)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(mlp_depth):
            self.convs.append(nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=True))
            self.norms.append(nn.BatchNorm2d(out_channels))
            in_channels = out_channels

    def forward(self, inputs):
        out = inputs
        out = self.convs[0](out)
        for idx in range(1, len(self.convs)):
            out = self.norms[idx](out)
            out = self.activation(out)
            out = self.dropout(out)
            out = self.convs[idx](out)

        return out


class MatmulConvBlock(nn.Module):
    def __init__(self, in_hidden_dim, out_hidden_dim, mlp_depth, drop_prob=0.0) -> None:
        super().__init__()
        self.mlp1 = MlpBlock(in_hidden_dim, out_hidden_dim, mlp_depth, drop_prob)
        self.mlp2 = MlpBlock(in_hidden_dim, out_hidden_dim, mlp_depth, drop_prob)

    def forward(self, x):
        mlp1 = self.mlp1(x)
        mlp2 = self.mlp2(x)
        mult = torch.matmul(mlp1, mlp2)
        out = torch.sqrt(torch.relu(mult)) - torch.sqrt(torch.relu(-mult))
        return out


class PPGNBlock(nn.Module):
    def __init__(self, hidden_dim, mlp_depth, drop_prob) -> None:
        super().__init__()
        self.matmul_conv = MatmulConvBlock(hidden_dim, mlp_depth, drop_prob)
        self.update = MlpBlock(hidden_dim * 2, hidden_dim, 2, drop_prob)

    def forward(self, batch: Batch):
        inputs = batch["dense_pair2o_h"]  # B, H, N_{2o}, N_{2o}
        # N_{2o} is the maximal number of nodes in a 2-order connected component
        h = self.matmul_conv(inputs)
        h = torch.cat((inputs, h), 1)
        h = self.update(h) + inputs
        batch["dense_pair2o_h"] = h
        return batch


class DenseBlock2O_PPGN(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if 2 == cfg.ehognns.highest_order:
            self.pair_encoding = HighestOrderPairEncoding(2)
        else:
            self.pair_encoding = HighOrderPairEncoding(2)
        ppgn_layers = [PPGNBlock() for _ in range(cfg.ehognns.num_layers_2o)]
        self.ppgn_layers = nn.ModuleList(ppgn_layers)
        self.pooling = pooling_dict(cfg.model.pooling)
        self.pair_agg_lin = nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim * 2)

    def forward(self, batch: Batch):
        k_pair_h = batch["2-pair_h"]
        k_pair_idx = batch["2-pair_index"]
        k_node_batch = batch["2-node_batch"]
        dense_k_pair_h = to_dense_adj(k_pair_idx, k_node_batch, k_pair_h, self.max_num_k_nodes)
        dense_k_pair_h = dense_k_pair_h.permute((0, 3, 1, 2)).contiguous()
        batch["dense_2-pair_h"] = dense_k_pair_h

        self.pair_encoding(batch)
        for ppgn_layer in self.ppgn_layers:
            batch = ppgn_layer(batch)

        dense_k_pair_h = batch["dense_2-pair_h"]
        flatten_h = dense_k_pair_h.permute((0, 2, 3, 1)).flatten(0, 2)
        idx = k_pair_idx[0] * self.max_num_k_nodes + k_pair_idx[1]
        k_pair_h = torch.select(flatten_h, 0, idx)
        batch["2-pair_h"] = k_pair_h

        pair_agg_x = self.pooling(k_pair_h, batch["2-pair_batch"], batch["num_2-components"])
        component_h = self.pair_agg_lin(pair_agg_x)
        if torch.all(torch.diff(batch["2-components_batch"]) == 1):
            batch["2-component_agg"] = component_h
        else:
            batch["2-component_agg"] = self.pooling(component_h, batch["2-components_batch"], batch["num_graphs"])
        return batch
