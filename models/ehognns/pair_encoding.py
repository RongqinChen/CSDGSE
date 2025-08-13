import torch
import torch_sparse
from torch import nn
from torch_geometric.data import Batch, Data
from torch_scatter import scatter


from models.input_encoder import edge_encoder_dict, node_encoder_dict
from utils import cfg
from .data import HierarchicalConnectedComponentData


class InitialPairEncoding(nn.Module):
    """Encode features for initial pairs"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden_dim = cfg.model.hidden_dim
        self.node_encoder1 = node_encoder_dict[cfg.model.node_encoder](hidden_dim)
        self.node_encoder2 = node_encoder_dict[cfg.model.node_encoder](hidden_dim)
        self.edge_encoder = edge_encoder_dict[cfg.model.edge_encoder](hidden_dim)

    def forward(self, batch: Data | Batch):
        node_h1 = self.node_encoder1(batch)['node_h']
        node_h2 = self.node_encoder2(batch)['node_h']
        batch = self.edge_encoder(batch)
        pair_idx = batch["1-pair_index"]
        pair_val = node_h1[pair_idx[0]] + node_h2[pair_idx[1]]
        edge_idx = batch["edge_index"]
        edge_val = batch["edge_h"]
        _, pair_h = torch_sparse.coalesce(
            torch.cat([pair_idx, edge_idx], dim=1),
            torch.cat([pair_val, edge_val], dim=0),
            batch.num_nodes, batch.num_nodes, op="add",
        )
        batch["1-pair_init_h"] = pair_h
        return batch


class HighestOrderPairEncoding(nn.Module):
    """Encode features for highest order pairs"""

    def __init__(self, order, max_num_k_nodes, use_bias=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.order = order
        self.max_num_k_nodes = max_num_k_nodes
        hidden_dim = cfg.model.hidden_dim
        self.selected_pair_lin = nn.Linear(hidden_dim, hidden_dim)
        self.pe_lin = nn.Linear(cfg.dataset.enc_dim, hidden_dim, use_bias)

    def forward(self, batch: HierarchicalConnectedComponentData):
        k = self.order
        init_h = batch["1-pair_init_h"]
        index_to_select = batch[f"index_to_select_{k}-pairs_from_init"]
        selected_pair_h = torch.select(init_h, 0, index_to_select)
        selected_pair_h = self.selected_pair_lin(selected_pair_h)
        k_pair_pe = batch[f"{k}-pair_pe"]
        k_pair_peh = self.pe_lin(k_pair_pe)
        k_pair_h = k_pair_peh + selected_pair_h
        batch[f"{k}-pair_h"] = k_pair_h
        return batch


class HighOrderPairEncoding(nn.Module):
    """Encode features for lower order pairs"""

    def __init__(self, order, higher_order, max_num_k_nodes, use_bias=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.order = order
        self.higher_order = higher_order
        self.max_num_k_nodes = max_num_k_nodes
        hidden_dim = cfg.model.hidden_dim
        self.selected_pair_lin = nn.Linear(hidden_dim, hidden_dim)
        self.pe_lin = nn.Linear(cfg.dataset.enc_dim, hidden_dim, use_bias)
        self.higher_order_pair_lin = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, batch: HierarchicalConnectedComponentData):
        k = self.order
        init_h = batch["1-pair_init_h"]
        index_to_select = batch[f"index_to_select_{k}-pairs_from_init"]
        selected_pair_h = torch.select(init_h, 0, index_to_select)
        selected_pair_h = self.selected_pair_lin(selected_pair_h)
        k_pair_pe = batch[f"{k}-pair_pe"]
        k_pair_peh = self.pe_lin(k_pair_pe)
        h = self.higher_order
        h_pair_h: torch.Tensor = batch[f"{h}-pair_h"]
        h_pair_h = self.higher_order_pair_lin(h_pair_h)
        num_k_pairs = k_pair_pe.size(0)
        index_to_scatter = batch[f"index_to_scatter_{h}-pairs_to_{k}-pairs"]
        scatter_h_pair_h = scatter(h_pair_h, index_to_scatter, 0, dim_size=num_k_pairs)
        k_pair_h = k_pair_peh + selected_pair_h + scatter_h_pair_h
        batch[f"{k}-pair_h"] = k_pair_h
        return batch


class FirstOrderPairEncoding(nn.Module):
    def __init__(self, use_bias, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.order = 1
        hidden_dim = cfg.model.hidden_dim
        self.pair_lin = nn.Linear(hidden_dim, hidden_dim)
        self.pe_lin = nn.Linear(cfg.dataset.enc_dim, hidden_dim, use_bias)
        self.higher_order_pair_lin = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, batch: HierarchicalConnectedComponentData):
        k = self.order
        pair_h = batch["1-pair_init_h"]
        pair_h = self.selected_pair_lin(pair_h)
        k_pair_pe = batch[f"{k}-pair_pe"]
        k_pair_peh = self.pe_lin(k_pair_pe)
        h = self.higher_order
        h_pair_h: torch.Tensor = batch[f"{h}-pair_h"]
        h_pair_h = self.higher_order_pair_lin(h_pair_h)
        num_k_pairs = k_pair_pe.size(0)
        index_to_scatter = batch[f"index_to_scatter_{h}-pairs_to_{k}-pairs"]
        scatter_h_pair_h = scatter(h_pair_h, index_to_scatter, 0, dim_size=num_k_pairs)
        k_pair_h = k_pair_peh + pair_h + scatter_h_pair_h
        batch[f"{k}-pair_h"] = k_pair_h
        return batch


class IsolatedNodeEncoding(nn.Module):
    """Encode features for initial pairs"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden_dim = cfg.model.hidden_dim
        self.encoder = node_encoder_dict[cfg.model.node_encoder](hidden_dim)

    def forward(self, batch: Data | Batch):
        batch['0-node_h'] = self.encoder(batch)['node_h']
        return batch
