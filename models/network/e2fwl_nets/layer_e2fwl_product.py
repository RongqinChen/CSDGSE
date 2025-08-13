import torch
from torch import nn
from torch_scatter import scatter
from utils import cfg
from models.act import act_dict
from transform.e2fwl import E2FwlData


class E2FwlProductLayer(nn.Module):
    def __init__(self):
        super().__init__()
        hidden_dim = cfg.model.hidden_dim

        self.l2conn_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            act_dict[cfg.model.act_type](),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.r2conn_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            act_dict[cfg.model.act_type](),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.e2conn_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            act_dict[cfg.model.act_type](),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, batch: E2FwlData):
        cpair, lpair, rpair = batch.conn_triple

        pair_x = batch["pair_h"]
        pair_x_l = self.l2conn_mlp(pair_x)
        pair_x_r = self.r2conn_mlp(pair_x)

        # update vn_plus_h
        neighbor_x = pair_x_l[lpair] * pair_x_r[rpair]
        neighbor_agg = scatter(neighbor_x, cpair, dim=0, dim_size=pair_x.size(0), reduce='sum')
        neighbor_agg = torch.sqrt(torch.relu(neighbor_agg)) - torch.sqrt(torch.relu(-neighbor_agg))

        pair_h = torch.cat([pair_x, neighbor_agg], dim=-1)
        pair_h = self.e2conn_mlp(pair_h) + pair_x
        batch["pair_h"] = pair_h

        return batch
