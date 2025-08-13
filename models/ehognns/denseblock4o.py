from itertools import permutations

import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_adj

from utils import cfg

from .pair_encoding import HighestOrderPairEncoding, HighOrderPairEncoding
from .pooling import pooling_dict


class Interactions4O(object):
    indices = None

    @staticmethod
    def _get_indices(pair4o_x):
        if Interactions4O.indices is None:
            num_nodes = pair4o_x.size(2)
            # assert num_nodes >= 4
            indices = list(permutations(range(num_nodes), 4))
            indices = torch.tensor(indices).to(pair4o_x.device)
            Interactions4O.indices = indices
            # N_{4o} * N_{4o}-1 * N_{4o}-2 * N_{4o}-3, 4
        return Interactions4O.indices

    @staticmethod
    def get_left_interactions(pair4o_x):
        # pair4o_x: B, H, N_{4o}, N_{4o}
        indices = Interactions4O._get_indices(pair4o_x)
        inter4o_x0 = pair4o_x[:, :, indices[0], indices[1]]
        inter4o_x1 = pair4o_x[:, :, indices[1], indices[2]]
        inter4o_x2 = pair4o_x[:, :, indices[2], indices[3]]
        inter4o_left = torch.cat((inter4o_x0, inter4o_x1, inter4o_x2), 1)
        # inter4o_left: B, 3H, N_{4o} * N_{4o}-1 * N_{4o}-2 * N_{4o}-3
        shape = pair4o_x.size(0), 3 * pair4o_x.size(1), pair4o_x.size(2), -1
        inter4o_left = inter4o_left.reshape(shape)
        return inter4o_left

    @staticmethod
    def get_right_interactions(pair4o_x):
        # pair4o_x: B, H, N_{4o}, N_{4o}
        indices = Interactions4O._get_indices(pair4o_x)
        inter4o_x0 = pair4o_x[:, :, indices[1], indices[2]]
        inter4o_x1 = pair4o_x[:, :, indices[2], indices[3]]
        inter4o_x2 = pair4o_x[:, :, indices[3], indices[0]]
        inter4o_right = torch.cat((inter4o_x0, inter4o_x1, inter4o_x2), 1)
        # inter4o_right: B, 3H, N_{4o}-1 * N_{4o}-2 * N_{4o}-3 * N_{4o}
        shape = pair4o_x.size(0), 3 * pair4o_x.size(1), -1, pair4o_x.size(2)
        inter4o_right = inter4o_right.reshape(shape)
        return inter4o_right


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
        self.mlp1 = MlpBlock(in_hidden_dim * 3, out_hidden_dim, mlp_depth, drop_prob)
        self.mlp2 = MlpBlock(in_hidden_dim * 3, out_hidden_dim, mlp_depth, drop_prob)

    def forward(self, batch):
        # N_{4o} is the maximal number of nodes in a 4-order connected component
        pair4o_h = batch["dense_4-pair_h"]  # B, H, N_{4o}, N_{4o}
        inter4o_left = Interactions4O.get_left_interactions(pair4o_h)
        inter4o_left = self.mlp1(inter4o_left)
        inter4o_right = Interactions4O.get_right_interactions(pair4o_h)
        inter4o_right = self.mlp2(inter4o_right)
        inter4o_mul = torch.matmul(inter4o_left, inter4o_right)
        # [B, H, N_{4o}, N_{4o}] <- [B, H, N_{4o}, N_{4o}-1 * N_{4o}-2 * N_{4o}-3]
        #                            x [B, H, N_{4o}-1 * N_{4o}-2 * N_{4o}-3, N_{4o}]
        inter4o_f = torch.sqrt(torch.relu(inter4o_mul)) - torch.sqrt(torch.relu(-inter4o_mul))
        return inter4o_f


class PPGNBlock4O(nn.Module):
    def __init__(self, hidden_dim, mlp_depth, drop_prob) -> None:
        super().__init__()
        self.matmul_conv = MatmulConvBlock(hidden_dim, mlp_depth, drop_prob)
        self.update = MlpBlock(hidden_dim * 2, hidden_dim, 2, drop_prob)

    def forward(self, batch: Batch):
        # N_{4o} is the maximal number of nodes in a 4-order connected component
        pair4o_x = batch["dense_4-pair_h"]  # B, H, N_{4o}, N_{4o}
        inter4o_f = self.matmul_conv(batch)  # B, H, N_{4o}, N_{4o}
        pair4o_f = torch.cat((pair4o_x, inter4o_f), 1)
        pair4o_h = self.update(pair4o_f) + pair4o_x
        batch["dense_4-pair_h"] = pair4o_h
        return batch


class DenseBlock4O(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if 4 == cfg.ehognns.highest_order:
            self.pair4o_encoding = HighestOrderPairEncoding(4)
        else:
            self.pair4o_encoding = HighOrderPairEncoding(4)
        ppgn4o_layers = [PPGNBlock4O() for _ in range(cfg.ehognns.num_layers_4o)]
        self.ppgn4o_layers = nn.ModuleList(ppgn4o_layers)
        self.pooling = pooling_dict(cfg.model.pooling)
        self.pair_agg_lin = nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim * 2)

    def forward(self, batch: Batch):
        self.pair4o_encoding(batch)
        k_pair_h = batch["4-pair_h"]
        k_pair_idx = batch["4-pair_index"]
        k_node_batch = batch["4-node_batch"]
        dense_k_pair_h = to_dense_adj(k_pair_idx, k_node_batch, k_pair_h, self.max_num_k_nodes)
        dense_k_pair_h = dense_k_pair_h.permute((0, 3, 1, 2)).contiguous()
        batch["dense_4-pair_h"] = dense_k_pair_h

        for ppgn4o_layer in self.ppgn4o_layers:
            batch = ppgn4o_layer(batch)

        dense_k_pair_h = batch["dense_4-pair_h"]
        flatten_h = dense_k_pair_h.permute((0, 2, 3, 1)).flatten(0, 2)
        idx = k_pair_idx[0] * self.max_num_k_nodes + k_pair_idx[1]
        k_pair_h = torch.select(flatten_h, 0, idx)
        batch["4-pair_h"] = k_pair_h

        pair_agg_x = self.pooling(k_pair_h, batch["4-pair_batch"], batch["num_4-components"])
        component_h = self.pair_agg_lin(pair_agg_x)
        if torch.all(torch.diff(batch["4-components_batch"]) == 1):
            batch["4-component_agg"] = component_h
        else:
            batch["4-component_agg"] = self.pooling(component_h, batch["4-components_batch"], batch["num_graphs"])
        return batch
