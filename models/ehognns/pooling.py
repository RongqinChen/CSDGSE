from torch import nn
from torch_scatter import scatter_add, scatter_mean
from utils import cfg


class AvgPooling(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # hidden_dim = cfg.model.hidden_dim
        # self.lin = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h, batch, num):
        out = scatter_mean(h, batch, 0, dim_size=num)
        # out = self.lin(out)
        return out


class SumPooling(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # hidden_dim = cfg.model.hidden_dim
        # self.lin = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h, batch, num):
        out = scatter_add(h, batch, 0, dim_size=num)
        # out = self.lin(out)
        return out


pooling_dict = {'avg': AvgPooling, 'sum': SumPooling}
