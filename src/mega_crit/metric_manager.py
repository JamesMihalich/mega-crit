from .criterion.metrics.average_surface_distance import AverageSurfaceDistance
from .criterion.metrics.hard_dice import HardDice
from .criterion.metrics.hausdorff import HausdorffDistance

import torch
from torch import nn

METRIC_REGISTRY = {
    "hausdorff": HausdorffDistance,
    "hard_dice": HardDice,
    "average_surface_distance": AverageSurfaceDistance,
}


class Metric(nn.Module):
    def __init__(self, metric: str, metric_kwargs: dict):

        self.metric_key = metric
        self.metric_kwargs = metric_kwargs

        if not METRIC_REGISTRY[self.metric_key]:
            raise ValueError(f"Unrecognized criterion: {self.metric_key}")

        self.metric = METRIC_REGISTRY[self.metric_key](self.metric_kwargs)

    def forward(self, gt: torch.Tensor, pred: torch.Tensor):

        if gt.shape != pred.shape:
            raise ValueError("Ground truth and prediction tensor must be the same shape")

        return self.metric(gt, pred)
