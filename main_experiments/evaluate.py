# Joe Goh Guan Wei
# AY25/26 FYP (Project No. A3252-251): 
# Sample Efficiency Analysis of Deep Learning in SAR Binary Semantic Segmentation for Polar Ice Monitoring
# 
# Main Sample Efficiency Experiment
#
# =============================================================================
# src/evaluate.py
# =============================================================================
# Computes evaluation metrics for binary segmentation:
#   - IoU  (Intersection over Union) — primary metric 
#   - F1 Score   
#   - Dice (same as F1 for binary)
#
# All metrics operate on batches of predictions and ground truth masks.
# =============================================================================

import torch
import numpy as np


def apply_threshold(predictions, threshold=0.5):
    """
    Convert raw sigmoid output probabilities to binary predictions.

    Args:
        predictions (torch.Tensor): Raw model output, shape (N, 1, H, W)
                                    Values in range [0, 1] after sigmoid
        threshold   (float):        Classification threshold (default 0.5)

    Returns:
        binary_preds (torch.Tensor): Binary tensor of same shape, values 0 or 1
    """
    # Apply sigmoid to convert logits to probabilities if not already done
    probs = torch.sigmoid(predictions)
    return (probs > threshold).float()


def compute_iou(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    Compute Intersection over Union (IoU) for binary segmentation.

    IoU = (Predicted ∩ Ground Truth) / (Predicted ∪ Ground Truth)
        = TP / (TP + FP + FN)

    Args:
        predictions (torch.Tensor): Model output, shape (N, 1, H, W)
        targets     (torch.Tensor): Ground truth masks, shape (N, 1, H, W)
        threshold   (float):        Binarisation threshold
        smooth      (float):        Small value to avoid division by zero

    Returns:
        iou (float): Mean IoU over the batch
    """
    preds = apply_threshold(predictions, threshold)

    # Flatten spatial dimensions for set operations: (N, H*W)
    preds   = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    # True Positives: both pred and target are 1
    intersection = (preds * targets).sum(dim=1)

    # Union: all positions where either pred or target is 1
    union = preds.sum(dim=1) + targets.sum(dim=1) - intersection

    iou_per_sample = (intersection + smooth) / (union + smooth)
    return iou_per_sample.mean().item()


def compute_dice(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    Compute Dice coefficient (equivalent to F1-score) for binary segmentation.

    Dice = 2 * |Predicted ∩ Ground Truth| / (|Predicted| + |Ground Truth|)
         = 2 * TP / (2*TP + FP + FN)

    Args:
        predictions (torch.Tensor): Model output, shape (N, 1, H, W)
        targets     (torch.Tensor): Ground truth masks, shape (N, 1, H, W)
        threshold   (float):        Binarisation threshold
        smooth      (float):        Small value to avoid division by zero

    Returns:
        dice (float): Mean Dice over the batch
    """
    preds = apply_threshold(predictions, threshold)

    preds   = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    dice_per_sample = (2. * intersection + smooth) / (
        preds.sum(dim=1) + targets.sum(dim=1) + smooth
    )
    return dice_per_sample.mean().item()


def compute_f1(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    Compute F1-score for binary segmentation.
    For binary segmentation, F1 = Dice coefficient.

    F1 = 2 * Precision * Recall / (Precision + Recall)

    Returns:
        f1 (float): F1-score (identical to Dice for binary case)
    """
    return compute_dice(predictions, targets, threshold, smooth)


def compute_precision_recall(predictions, targets, threshold=0.5, smooth=1e-6):
    """
    Compute Precision and Recall for binary segmentation.

    Precision = TP / (TP + FP)  — of all predicted ice pixels, how many are correct?
    Recall    = TP / (TP + FN)  — of all actual ice pixels, how many did we find?

    Args:
        predictions (torch.Tensor): Model output logits, shape (N, 1, H, W)
        targets     (torch.Tensor): Ground truth masks, shape (N, 1, H, W)
        threshold   (float):        Binarisation threshold
        smooth      (float):        Small value to avoid division by zero

    Returns:
        precision (float), recall (float): Mean values over the batch
    """
    preds = apply_threshold(predictions, threshold)

    preds   = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    tp = (preds * targets).sum(dim=1)
    fp = (preds * (1 - targets)).sum(dim=1)
    fn = ((1 - preds) * targets).sum(dim=1)

    precision_per_sample = (tp + smooth) / (tp + fp + smooth)
    recall_per_sample    = (tp + smooth) / (tp + fn + smooth)

    return precision_per_sample.mean().item(), recall_per_sample.mean().item()


def compute_all_metrics(predictions, targets, threshold=0.5):
    """
    Compute all three metrics at once.

    Args:
        predictions (torch.Tensor): Model output logits, shape (N, 1, H, W)
        targets     (torch.Tensor): Ground truth masks, shape (N, 1, H, W)
        threshold   (float):        Binarisation threshold

    Returns:
        metrics (dict): {"iou": float, "dice": float, "f1": float,
                         "precision": float, "recall": float}
    """
    iou  = compute_iou(predictions, targets, threshold)
    dice = compute_dice(predictions, targets, threshold)
    f1   = compute_f1(predictions, targets, threshold)
    precision, recall = compute_precision_recall(predictions, targets, threshold)

    return {"iou": iou, "dice": dice, "f1": f1,
            "precision": precision, "recall": recall}


class MetricsTracker:
    """
    Accumulates metrics over an entire epoch and computes averages.

    Usage:
        tracker = MetricsTracker()
        for batch in dataloader:
            preds, targets = ...
            tracker.update(preds, targets)
        epoch_metrics = tracker.compute()
        tracker.reset()
    """

    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        """Clear accumulated values at the start of each epoch."""
        self.iou_sum       = 0.0
        self.dice_sum      = 0.0
        self.f1_sum        = 0.0
        self.precision_sum = 0.0
        self.recall_sum    = 0.0
        self.loss_sum      = 0.0
        self.n_batches     = 0

    def update(self, predictions, targets, loss=None):
        """
        Add metrics from one batch.

        Args:
            predictions (torch.Tensor): Model output, shape (N, 1, H, W)
            targets     (torch.Tensor): Ground truth, shape (N, 1, H, W)
            loss        (float or None): Batch loss value (optional)
        """
        metrics = compute_all_metrics(predictions, targets, self.threshold)
        self.iou_sum       += metrics["iou"]
        self.dice_sum      += metrics["dice"]
        self.f1_sum        += metrics["f1"]
        self.precision_sum += metrics["precision"]
        self.recall_sum    += metrics["recall"]
        if loss is not None:
            self.loss_sum += loss
        self.n_batches += 1

    def compute(self):
        """
        Compute mean metrics over all accumulated batches.

        Returns:
            dict: {"iou", "dice", "f1", "loss"} — all averaged
        """
        if self.n_batches == 0:
            return {"iou": 0, "dice": 0, "f1": 0,
                    "precision": 0, "recall": 0, "loss": 0}
        return {
            "iou":       self.iou_sum       / self.n_batches,
            "dice":      self.dice_sum      / self.n_batches,
            "f1":        self.f1_sum        / self.n_batches,
            "precision": self.precision_sum / self.n_batches,
            "recall":    self.recall_sum    / self.n_batches,
            "loss":      self.loss_sum      / self.n_batches,
        }
