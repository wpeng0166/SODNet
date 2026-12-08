import torch.nn.functional as F
import torch.nn as nn


class MultiClassDiceLoss(nn.Module):

    def __init__(self, weight=None, ignore_index=None, smooth=1e-05):
        super(MultiClassDiceLoss, self).__init__()
        self.weight = weight
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, input, target):
        """
        input: Tensor of shape (B, C, H, W) - probabilities or logits (after softmax)
        target: Tensor of shape (B, H, W) - class indices
        """
        if input.size(1) == 1:
            input = input.squeeze(1)
            target = target.float()
            inter = (input * target).sum()
            dice = (2.0 * inter + self.smooth) / (input.sum() + target.sum() + self.smooth)
            return 1 - dice
        input = F.softmax(input, dim=1)
        total_loss = 0.0
        num_classes = input.size(1)
        for c in range(num_classes):
            if self.ignore_index is not None and c == self.ignore_index:
                continue
            pred_flat = input[:, c, :, :].contiguous().view(-1)
            target_flat = (target == c).float().view(-1)
            intersection = (pred_flat * target_flat).sum()
            dice_score = (2.0 * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)
            class_loss = 1 - dice_score
            if self.weight is not None:
                class_loss = class_loss * self.weight[c]
            total_loss += class_loss
        return total_loss / num_classes
