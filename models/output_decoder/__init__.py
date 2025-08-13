"""
Different output decoders for different datasets/tasks.
"""

from torch import nn
from torch_geometric.data import Batch


class GraphClassification(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super(GraphClassification, self).__init__()
        self.classifier = nn.Linear(in_channels, out_channels)

    def forward(self, batch: Batch) -> Batch:
        batch["graph_pred"] = self.classifier(batch["graph_h"])
        return batch


class GraphClassificationBN(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super(GraphClassificationBN, self).__init__()
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.Linear(in_channels, out_channels)
        )

    def forward(self, batch: Batch) -> Batch:
        batch["graph_pred"] = self.classifier(batch["graph_h"])
        return batch


class GraphClassificationBN2(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super(GraphClassificationBN2, self).__init__()
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.ReLU(),
            nn.Linear(in_channels, in_channels // 2),
            nn.BatchNorm1d(in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, out_channels)
        )

    def forward(self, batch: Batch) -> Batch:
        batch["graph_pred"] = self.classifier(batch["graph_h"])
        return batch


class GraphRegression(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super(GraphRegression, self).__init__()
        self.regressor = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2), nn.ReLU(),
            nn.Linear(in_channels // 2, in_channels // 4), nn.ReLU(),
            nn.Linear(in_channels // 4, out_channels)
        )

    def forward(self, batch: Batch) -> Batch:
        batch["graph_pred"] = self.regressor(batch["graph_h"])
        return batch


class NodeClassification(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super(NodeClassification, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2), nn.ReLU(),
            nn.Linear(in_channels // 2, out_channels)
        )

    def forward(self, batch: Batch) -> Batch:
        batch["node_pred"] = self.classifier(batch["node_h"])
        return batch


class NodeRegression(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super(NodeRegression, self).__init__()
        self.regressor = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2), nn.ReLU(),
            nn.Linear(in_channels // 2, out_channels)
        )

    def forward(self, batch: Batch) -> Batch:
        batch["node_pred"] = self.regressor(batch["node_h"])
        return batch


output_decoder_dict = {
    "graph_classification": GraphClassification,
    "graph_classification_bn": GraphClassificationBN,
    "graph_classification_bn2": GraphClassificationBN2,
    "graph_regression": GraphRegression,
    "node_classification": NodeClassification,
    "node_regression": NodeRegression,
}

__all__ = ["output_decoder_dict"]
