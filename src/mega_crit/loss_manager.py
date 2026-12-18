import torch
from torch import nn

from .criterion.losses.soft_dice import SoftDiceLoss
from .criterion.losses.soft_dice_ce import SoftDiceCELoss
from .criterion.losses.htls import HTLS

from .criterion.metrics.hard_dice import HardDice


LOSS_REGISTRY = {
    "soft_dice": SoftDiceLoss,
    "soft_dice_dsc": SoftDiceCELoss,
    "hard_dice": HardDice,
    "htls": HTLS,
}


class Loss(nn.Module):
    def __init__(self, loss: str, loss_kwargs: dict):

        super().__init__()

        self.loss_key = loss
        self.loss_kwargs = loss_kwargs

        if not LOSS_REGISTRY[self.loss_key]:
            raise ValueError(f"Unrecognized criterion: {self.criterion}")

        self.loss = LOSS_REGISTRY[self.loss_key](self.loss_kwargs)

    def forward(self, gt: torch.Tensor, pred: torch.Tensor):

        if gt.shape != pred.shape:
            raise ValueError("Ground truth and prediction tensors are not the same shape")

        # criterions are always defined with their forward being pred, gt in that order!
        return self.loss(pred, gt)
