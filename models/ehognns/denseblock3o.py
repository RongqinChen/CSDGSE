from itertools import permutations

import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_adj

from utils import cfg

from .pair_encoding import HighestOrderPairEncoding, HighOrderPairEncoding
from .pooling import pooling_dict


class Interactions3O(object):
    indices = None

    @staticmethod
    def _get_indices(pair3o_x):
        if Interactions3O.indices is None:
            num_nodes = pair3o_x.size(2)
            # assert num_nodes >= 3
            indices = list(permutations(range(num_nodes), 3))
            indices = torch.tensor(indices).to(pair3o_x.device)
            Interactions3O.indices = indices
            # N_{3o} * N_{3o}-1 * N_{3o}-2, 3
        return Interactions3O.indices

    @staticmethod
    def get_left_interactions(pair3o_x):
        # pair3o_x: B, H, N_{3o}, N_{3o}
        indices = Interactions3O._get_indices(pair3o_x)
        inter3o_x0 = pair3o_x[:, :, indices[0], indices[1]]
        inter3o_x1 = pair3o_x[:, :, indices[1], indices[2]]
        inter3o_left = torch.cat((inter3o_x0, inter3o_x1), 1)
        # inter3o_left: B, 2H, N_{3o} * N_{3o}-1 * N_{3o}-2
        shape = pair3o_x.size(0), 2 * pair3o_x.size(1), pair3o_x.size(2), -1
        inter3o_left = inter3o_left.reshape(shape)
        return inter3o_left

    @staticmethod
    def get_right_interactions(pair3o_x):
        # pair3o_x: B, H, N_{3o}, N_{3o}
        indices = Interactions3O._get_indices(pair3o_x)
        inter3o_x0 = pair3o_x[:, :, indices[1], indices[2]]
        inter3o_x1 = pair3o_x[:, :, indices[2], indices[0]]
        inter3o_right = torch.cat((inter3o_x0, inter3o_x1), 1)
        # inter3o_right: B, 2H, N_{3o}-1 * N_{3o}-2 * N_{3o}
        shape = pair3o_x.size(0), 2 * pair3o_x.size(1), -1, pair3o_x.size(2)
        inter3o_right = inter3o_right.reshape(shape)
        return inter3o_right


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
        self.mlp1 = MlpBlock(in_hidden_dim * 2, out_hidden_dim, mlp_depth, drop_prob)
        self.mlp2 = MlpBlock(in_hidden_dim * 2, out_hidden_dim, mlp_depth, drop_prob)

    def forward(self, batch):
        # N_{3o} is the maximal number of nodes in a 3-order connected component
        pair3o_h = batch["dense_pair3o_h"]  # B, H, N_{3o}, N_{3o}
        inter3o_left = Interactions3O.get_left_interactions(pair3o_h)
        inter3o_left = self.mlp1(inter3o_left)
        inter3o_right = Interactions3O.get_right_interactions(pair3o_h)
        inter3o_right = self.mlp2(inter3o_right)
        inter3o_mul = torch.matmul(inter3o_left, inter3o_right)
        # [B, H, N_{3o}, N_{3o}] <- [B, H, N_{3o}, N_{3o}-1 * N_{3o}-2] x [B, H, N_{3o}-1 * N_{3o}-2, N_{3o}]
        inter3o_f = torch.sqrt(torch.relu(inter3o_mul)) - torch.sqrt(torch.relu(-inter3o_mul))
        return inter3o_f


class PPGNBlock3O(nn.Module):
    def __init__(self, hidden_dim, mlp_depth, drop_prob) -> None:
        super().__init__()
        self.matmul_conv = MatmulConvBlock(hidden_dim, mlp_depth, drop_prob)
        self.update = MlpBlock(hidden_dim * 2, hidden_dim, 2, drop_prob)

    def forward(self, batch: Batch):
        # N_{3o} is the maximal number of nodes in a 3-order connected component
        pair3o_x = batch["dense_pair3o_h"]  # B, H, N_{3o}, N_{3o}
        inter3o_f = self.matmul_conv(batch)  # B, H, N_{3o}, N_{3o}
        pair3o_f = torch.cat((pair3o_x, inter3o_f), 1)
        pair3o_h = self.update(pair3o_f) + pair3o_x
        batch["dense_pair3o_h"] = pair3o_h
        return batch


class DenseBlock3O(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if 3 == cfg.ehognns.highest_order:
            self.pair_encoding = HighestOrderPairEncoding(3)
        else:
            self.pair_encoding = HighOrderPairEncoding(3)
        ppgn3o_layers = [PPGNBlock3O() for _ in range(cfg.ehognns.num_layers_3o)]
        self.ppgn3o_layers = nn.ModuleList(ppgn3o_layers)
        self.pooling = pooling_dict(cfg.model.pooling)
        self.pair_agg_lin = nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim * 2)

    def forward(self, batch: Batch):
        self.pair_encoding(batch)
        k_pair_h = batch["3-pair_h"]
        k_pair_idx = batch["3-pair_index"]
        k_node_batch = batch["3-node_batch"]
        dense_k_pair_h = to_dense_adj(k_pair_idx, k_node_batch, k_pair_h, self.max_num_k_nodes)
        dense_k_pair_h = dense_k_pair_h.permute((0, 3, 1, 2)).contiguous()
        batch["dense_3-pair_h"] = dense_k_pair_h

        for ppgn3o_layer in self.ppgn3o_layers:
            batch = ppgn3o_layer(batch)

        dense_k_pair_h = batch["dense_3-pair_h"]
        flatten_h = dense_k_pair_h.permute((0, 2, 3, 1)).flatten(0, 2)
        idx = k_pair_idx[0] * self.max_num_k_nodes + k_pair_idx[1]
        k_pair_h = torch.select(flatten_h, 0, idx)
        batch["3-pair_h"] = k_pair_h

        pair_agg_x = self.pooling(k_pair_h, batch["3-pair_batch"], batch["num_3-components"])
        component_h = self.pair_agg_lin(pair_agg_x)
        if torch.all(torch.diff(batch["3-components_batch"]) == 1):
            batch["3-component_agg"] = component_h
        else:
            batch["3-component_agg"] = self.pooling(component_h, batch["3-components_batch"], batch["num_graphs"])
        return batch
