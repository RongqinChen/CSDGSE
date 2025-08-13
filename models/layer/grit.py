import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_scatter import scatter, scatter_add, scatter_max

from models.act import act_dict


class GRIT_Layer(nn.Module):
    def __init__(
        self, hidden_dim, attn_heads, clamp,
        attn_drop_prob, drop_prob, weight_fn, agg, act_type, norm_type,
        degree_scaler="log(1+deg)"
    ):
        super().__init__()
        self.attn_heads = attn_heads
        self.attn_dim = hidden_dim // attn_heads
        self.clamp = clamp
        self.weight_fn = weight_fn
        self.agg = agg
        self.degree_scaler = degree_scaler
        self.act = act_dict[act_type]()
        self.dropout = nn.Dropout(drop_prob)
        self.attn_dropout = nn.Dropout(attn_drop_prob)

        self.q_lin = nn.Linear(hidden_dim, hidden_dim)
        self.k_lin = nn.Linear(hidden_dim, hidden_dim, False)
        self.v_lin = nn.Linear(hidden_dim, hidden_dim, False)
        self.p_lin = nn.Linear(hidden_dim, 2 * hidden_dim)

        self.w_score = nn.Parameter(torch.zeros(self.attn_dim, self.attn_heads, 1))
        self.w_pair = nn.Parameter(torch.zeros(self.attn_dim, self.attn_heads, self.attn_dim))
        self.w_degree = nn.Parameter(torch.zeros(1, hidden_dim, 2))

        self.node_upd = nn.Linear(hidden_dim, hidden_dim)
        self.pair_upd = nn.Linear(hidden_dim, hidden_dim)

        self.node_ffn_lin1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.node_ffn_lin2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.node_ffn_norm1 = nn.BatchNorm1d(hidden_dim)
        self.node_ffn_norm2 = nn.BatchNorm1d(hidden_dim)

        self.pair_ffn_norm1 = nn.BatchNorm1d(hidden_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.q_lin.weight)
        nn.init.xavier_normal_(self.k_lin.weight)
        nn.init.xavier_normal_(self.v_lin.weight)
        nn.init.xavier_normal_(self.p_lin.weight)

        nn.init.xavier_normal_(self.w_score)
        nn.init.xavier_normal_(self.w_pair)
        nn.init.xavier_normal_(self.w_degree)

    def forward(self, batch: Data | Batch):
        node_x = batch["node_h"]
        dst, src = batch["pair_index"]

        Qh = self.q_lin(node_x)
        Kh = self.k_lin(node_x)
        Vh = self.v_lin(node_x)
        Qdst = Qh[dst]
        Ksrc = Kh[src]
        Vsrc = Vh[src]

        pair_x = batch["pair_h"]
        pair_wb: Tensor = self.p_lin(pair_x)
        pair_wb = pair_wb.view((-1, 2, self.attn_heads * self.attn_dim))
        pair_wb = pair_wb.transpose(0, 1).contiguous()
        pair_w, pair_b = pair_wb[0], pair_wb[1]

        pair_mul: Tensor = (Qdst + Ksrc) * pair_w
        pair_mul = torch.sqrt(torch.relu(pair_mul)) - torch.sqrt(torch.relu(-pair_mul))
        pair_mul = pair_mul + pair_b

        pair_h = self.act(pair_mul)

        pair_msg = score = pair_h.view(-1, self.attn_heads, self.attn_dim)
        score = torch.einsum("ehd,dhc->ehc", score, self.w_score)
        # score: #pair, self.attn_heads, 1
        score = torch.clamp(score, min=-self.clamp, max=self.clamp)
        score = pyg_softmax(score, dst, batch.num_nodes)
        score = self.attn_dropout(score)

        # Aggregate with Attn-Score
        src_h = Vsrc.view(-1, self.attn_heads, self.attn_dim)
        src_agg = scatter(src_h * score, dst, dim=0, reduce='add')
        pair_agg = scatter(pair_msg * score, dst, dim=0, reduce='add')
        pair_agg = torch.einsum("nhd,dhc->nhc", pair_agg, self.w_pair)
        n_agg = src_agg + pair_agg
        node_h = n_agg.flatten(1)
        node_h = self.dropout(node_h)

        # degree scaler
        node_h = torch.stack([node_h, node_h * batch[self.degree_scaler]], dim=-1)
        node_h = (node_h * self.w_degree).sum(dim=-1)

        node_h = self.node_upd(node_h)
        pair_h = self.dropout(pair_h)
        pair_h = self.pair_upd(pair_h)

        node_h = node_h + node_x
        node_h = self.node_ffn_norm1(node_h)
        node_h_res2 = node_h
        node_h = self.node_ffn_lin1(node_h)
        node_h = self.act(node_h)
        node_h = self.dropout(node_h)
        node_h = self.node_ffn_lin2(node_h)
        node_h = node_h + node_h_res2
        node_h = self.node_ffn_norm2(node_h)

        pair_h = pair_h + pair_x
        pair_h = self.pair_ffn_norm1(pair_h)

        batch["node_h"] = node_h
        batch["pair_h"] = pair_h
        return batch


def pyg_softmax(src, index, num_nodes):
    r"""Computes a sparsely evaluated softmax.
    Given a value tensor :attr:`src`, this function first groups the values
    along the first dimension based on the indices specified in :attr:`index`,
    and then proceeds to compute the softmax individually for each group.

    Args:
        src (Tensor): The source tensor.
        index (LongTensor): The indices of elements for applying the softmax.
        num_nodes (int, optional): The number of nodes, *i.e.*
            :obj:`max_val + 1` of :attr:`index`. (default: :obj:`None`)

    :rtype: :class:`Tensor`
    """

    out = src - scatter_max(src, index, dim=0, dim_size=num_nodes)[0][index]
    out = out.exp()
    out = out / (scatter_add(out, index, dim=0, dim_size=num_nodes)[index] + 1e-16)
    return out
