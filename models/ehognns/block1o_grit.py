import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import softmax
from torch_scatter import scatter_add

from models.act import act_dict
from utils import cfg

from .pair_encoding import FirstOrderPairEncoding
from .pooling import pooling_dict


class GRIT_Layer(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.act = act_dict[cfg.ehognns.act]

        hidden_dim = cfg.ehognns.hidden_dim
        self.pair_weight = nn.Parameter(torch.empty((3 * hidden_dim, hidden_dim)))
        self.pair_bias = nn.Parameter(torch.empty(hidden_dim))
        self.pair_wb_lin = nn.Linear(hidden_dim, 2 * hidden_dim)

        self.attn_heads = attn_heads = cfg.ehognns.attn_heads
        self.attn_dim = attn_dim = hidden_dim // attn_heads
        self.w_score = nn.Parameter(torch.zeros(attn_dim, attn_heads, 1))
        self.w_conn = nn.Parameter(torch.zeros(1, hidden_dim, 2))

        self.node_ffn_lin1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.pair_ffn_lin1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.node_ffn_lin2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.pair_ffn_lin2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.node_ffn_norm1 = nn.BatchNorm1d(hidden_dim)
        self.pair_ffn_norm1 = nn.BatchNorm1d(hidden_dim)
        self.node_ffn_norm2 = nn.BatchNorm1d(hidden_dim)
        self.pair_ffn_norm2 = nn.BatchNorm1d(hidden_dim)

    def reset_parameters(self):
        nn.init.xavier_normal_(self.pair_weight)
        nn.init.zeros_(self.pair_bias)
        nn.init.xavier_normal_(self.pair_wb_lin.weight)
        nn.init.zeros_(self.pair_wb_lin.bias)
        nn.init.xavier_normal_(self.w_score)
        nn.init.xavier_normal_(self.w_conn)
        nn.init.xavier_normal_(self.node_ffn_lin1.weight)
        nn.init.xavier_normal_(self.node_ffn_lin2.weight)
        nn.init.xavier_normal_(self.pair_ffn_lin1.weight)
        nn.init.xavier_normal_(self.pair_ffn_lin2.weight)
        nn.init.zeros_(self.node_ffn_lin1.bias)
        nn.init.zeros_(self.node_ffn_lin2.bias)
        nn.init.zeros_(self.pair_ffn_lin1.bias)
        nn.init.zeros_(self.pair_ffn_lin2.bias)

    def forward(self, batch: Data | Batch):
        node_x = batch["node_h"]
        Qh, Kh, Vh = F._in_projection_packed(node_x, node_x, node_x, self.pair_weight)
        dst, src = batch["1-pair_index"]
        Qdst = Qh[dst]
        Ksrc = Kh[src]
        Vsrc = Vh[src]

        pair_x = batch["1-pair_h"]
        pair_wb: Tensor = self.pair_wb_lin(pair_x)
        pair_wb = pair_wb.view((-1, 2, self.attn_heads * self.attn_dim))
        pair_wb = pair_wb.transpose(0, 1).contiguous()
        pair_w, pair_b = pair_wb[0], pair_wb[1]

        pair_mul: Tensor = (Qdst + Ksrc + self.pair_bias) * pair_w
        pair_mul = torch.sqrt(torch.relu(pair_mul)) - torch.sqrt(torch.relu(-pair_mul))
        pair_mul = pair_mul + pair_b
        pair_mul = self.act(pair_mul)
        pair_mul = self.dropout(pair_mul)

        pair_msg = score = pair_mul.view(-1, self.attn_heads, self.attn_dim)
        score = torch.einsum("ehd,dhc->ehc", score, self.w_score)
        # score: #pair, self.attn_heads, 1
        score = torch.clamp(score, min=-self.clamp, max=self.clamp)
        score = softmax(score, dst, num_nodes=batch.num_nodes)
        score = self.attn_dropout(score)

        # Aggregate with Attn-Score
        src_h = Vsrc.view(-1, self.attn_heads, self.attn_dim)
        src_agg = scatter_add(src_h * score, dst, dim=0)
        pair_agg = scatter_add(pair_msg * score, dst, dim=0)
        node_agg = src_agg + pair_agg
        node_h = node_agg.flatten(1)
        node_h = self.dropout(node_h)

        # connectivity scaler
        node_h = torch.stack([node_h, node_h * batch["log(e+conn)"]], dim=-1)
        node_h = (node_h * self.w_conn).sum(dim=-1)

        node_h = node_h + node_x
        node_h = self.node_ffn_norm1(node_h)
        node_h_res2 = node_h
        node_h = self.node_ffn_lin1(node_h)
        node_h = self.act(node_h)
        node_h = self.dropout(node_h)
        node_h = self.node_ffn_lin2(node_h)
        node_h = node_h + node_h_res2
        node_h = self.node_ffn_norm2(node_h)

        pair_h = pair_mul + pair_x
        pair_h = self.pair_ffn_norm1(pair_h)
        pair_h_res2 = pair_h
        pair_h = self.pair_ffn_lin1(pair_h)
        pair_h = self.act(pair_h)
        pair_h = self.dropout(pair_h)
        pair_h = self.pair_ffn_lin2(pair_h)
        pair_h = pair_h + pair_h_res2
        pair_h = self.pair_ffn_norm2(pair_h)

        batch["node_h"] = node_h
        batch["1-pair_h"] = pair_h
        return batch


class Block1O_GRIT(nn.Module):
    def __init__(self, *args, **kwargs):
        self.num_layers_1o = cfg.ehognns.num_layers_1o
        hidden_dim = cfg.ehognns.hidden_dim
        self.pair_encoding = FirstOrderPairEncoding()
        self.grit_layers = nn.ModuleList([GRIT_Layer() for _ in range(self.num_layers_1o)])
        self.pooling = pooling_dict(cfg.ehognns.pooling)
        self.node_agg_lin = nn.Linear(hidden_dim, hidden_dim * 2)
        self.pair_agg_lin = nn.Linear(hidden_dim, hidden_dim * 2)
        self.component_lin = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.act = act_dict[cfg.ehognns.act]

    def forward(self, batch: Data | Batch):
        self.pair_encoding(batch)
        for grit_layer in self.grit_layers:
            batch = grit_layer(batch)

        node_agg_x = self.pooling(batch["node_h"], batch["node_batch"], batch["num_1-components"])
        pair_agg_x = self.pooling(batch["1-pair_h"], batch["1-pair_batch"], batch["num_1-components"])
        node_agg_h = self.node_agg_lin(node_agg_x)
        pair_agg_h = self.pair_agg_lin(pair_agg_x)
        component_x = self.act(node_agg_h + pair_agg_h)
        component_h = self.component_lin(component_x)
        if torch.all(torch.diff(batch["1-components_batch"]) == 1):
            batch["1-component_agg"] = component_h
        else:
            batch["1-component_agg"] = self.pooling(component_h, batch["1-components_batch"], batch["num_graphs"])
        return batch
