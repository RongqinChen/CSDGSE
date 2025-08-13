import torch
from typing import Optional
from torch_geometric.nn import Linear
from .jump_knowledge import JumpingKnowledge
from models.act import act_dict


class MLP(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        weight_initializer: Optional[str] = None,
        bias_initializer: Optional[str] = None,
        act: str = 'relu',
    ) -> None:
        super().__init__()
        self.module_seq = torch.nn.Sequential(
            Linear(in_channels, out_channels, bias, weight_initializer, bias_initializer),
            act_dict[act](),
            Linear(out_channels, out_channels, bias, weight_initializer, bias_initializer)
        )


layer_dict = {
    "linear": Linear,
    "mlp": MLP,
    "jk": JumpingKnowledge,
}
