# Joe Goh Guan Wei
# AY25/26 FYP (Project No. A3252-251): 
# Sample Efficiency Analysis of Deep Learning in SAR Binary Semantic Segmentation for Polar Ice Monitoring
# 
# Main Sample Efficiency Experiment
#
# =============================================================================
# src/train.py
# =============================================================================
# Contains the training loop for one full experiment run:
#   - One architecture, one dataset size, one CV fold
#   - Includes: loss computation, optimiser step, validation, early stopping,
#               learning rate scheduling, checkpoint saving
# =============================================================================

import os
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from src.evaluate import MetricsTracker


# =============================================================================
# Loss Function
# =============================================================================

class BCEDiceLoss(nn.Module):
    """
    Combined Binary Cross-Entropy (BCE) + Dice Loss.

    - BCE penalises wrong predictions at the pixel level
    - Dice Loss directly optimises the overlap metric (similar to IoU)
    - Together they handle class imbalance better than BCE alone
      (important because ice/water patches may be unevenly distributed)

    Loss = BCE + Dice
    """

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.bce  = nn.BCEWithLogitsLoss()  # Includes sigmoid internally
        self.smooth = smooth

    def dice_loss(self, predictions, targets):
        # Apply sigmoid to get probabilities
        probs = torch.sigmoid(predictions)

        # Flatten: (N, 1, H, W) -> (N, H*W)
        probs   = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        dice = (2. * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        return 1 - dice.mean()  # minimise 1 - Dice

    def forward(self, predictions, targets):
        bce_loss  = self.bce(predictions, targets)
        dice_loss = self.dice_loss(predictions, targets)
        return bce_loss + dice_loss


# =============================================================================
# Training Loop
# =============================================================================

def train_one_epoch(model, dataloader, optimiser, loss_fn, device, tracker):
    """
    Run one full pass through the training data.

    Args:
        model      (nn.Module):     The segmentation model
        dataloader (DataLoader):    Training data
        optimiser  (Optimizer):     Adam optimiser
        loss_fn    (nn.Module):     BCEDiceLoss
        device     (str):           "cuda" or "cpu"
        tracker    (MetricsTracker): Accumulates metrics across batches

    Returns:
        metrics (dict): {"iou", "dice", "f1", "loss"} averaged over epoch
    """
    model.train()  # Set model to training mode (enables dropout, batch norm updates)
    tracker.reset()

    for images, masks in dataloader:
        # Move data to GPU (or CPU if no GPU available)
        images = images.to(device)
        masks  = masks.to(device)

        # Zero gradients from previous step
        optimiser.zero_grad()

        # Forward pass: get model predictions
        predictions = model(images)  # Shape: (N, 1, 32, 32) — raw logits

        # Compute loss
        loss = loss_fn(predictions, masks)

        # Backward pass: compute gradients
        loss.backward()

        # Update model weights
        optimiser.step()

        # Accumulate metrics (detach from computation graph for efficiency)
        tracker.update(predictions.detach(), masks, loss.item())

    return tracker.compute()


def validate_one_epoch(model, dataloader, loss_fn, device, tracker):
    """
    Run one full pass through the validation data (no weight updates).

    Args:
        model      (nn.Module):     The segmentation model
        dataloader (DataLoader):    Validation data
        loss_fn    (nn.Module):     BCEDiceLoss
        device     (str):           "cuda" or "cpu"
        tracker    (MetricsTracker): Accumulates metrics across batches

    Returns:
        metrics (dict): {"iou", "dice", "f1", "loss"} averaged over epoch
    """
    model.eval()   # Set model to evaluation mode (disables dropout, freezes batch norm)
    tracker.reset()

    with torch.no_grad():  # No gradient computation needed for validation
        for images, masks in dataloader:
            images = images.to(device)
            masks  = masks.to(device)

            predictions = model(images)
            loss = loss_fn(predictions, masks)
            tracker.update(predictions, masks, loss.item())

    return tracker.compute()


def run_experiment(model, train_loader, val_loader, config, checkpoint_path,
                   verbose=True):
    """
    Train a model for one full experiment (all epochs, with early stopping).

    Args:
        model            (nn.Module):  Initialised model
        train_loader     (DataLoader): Training data
        val_loader       (DataLoader): Validation data
        config           (module):     experiment_config with hyperparameters
        checkpoint_path  (str):        Where to save the best model weights
        verbose          (bool):       Whether to print epoch-by-epoch progress

    Returns:
        history (dict): Training history with lists of per-epoch metrics
            {
                "train_loss": [...], "train_iou": [...], ...
                "val_loss":   [...], "val_iou":   [...], ...
                "best_val_iou": float,
                "best_epoch": int
            }
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"  Training on: {device}")
    model = model.to(device)

    # Optimiser: Adam
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    # Learning rate scheduler: reduce LR when val IoU stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser,
        mode="max",              #  want to maximise IoU
        patience=config.LR_PATIENCE,
        factor=config.LR_FACTOR,
    )

    loss_fn = BCEDiceLoss()

    # Metric trackers for train and validation
    train_tracker = MetricsTracker(threshold=config.THRESHOLD)
    val_tracker   = MetricsTracker(threshold=config.THRESHOLD)

    # History: store metrics for every epoch (used for plotting later)
    history = {
        "train_loss": [], "train_iou": [], "train_dice": [], "train_f1": [],
        "val_loss":   [], "val_iou":   [], "val_dice":   [], "val_f1":   [],
        "best_val_iou": 0.0,
        "best_epoch": 0,
    }

    # Early stopping state
    early_stop_counter = 0
    best_val_iou = 0.0

    for epoch in range(1, config.NUM_EPOCHS + 1):

        # --- Training ---
        train_metrics = train_one_epoch(
            model, train_loader, optimiser, loss_fn, device, train_tracker
        )

        # --- Validation ---
        val_metrics = validate_one_epoch(
            model, val_loader, loss_fn, device, val_tracker
        )

        # --- Record history ---
        history["train_loss"].append(train_metrics["loss"])
        history["train_iou"].append(train_metrics["iou"])
        history["train_dice"].append(train_metrics["dice"])
        history["train_f1"].append(train_metrics["f1"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_iou"].append(val_metrics["iou"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_f1"].append(val_metrics["f1"])

        # --- Learning rate scheduling ---
        scheduler.step(val_metrics["iou"])

        # --- Save best model checkpoint ---
        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            history["best_val_iou"] = best_val_iou
            history["best_epoch"]   = epoch
            early_stop_counter = 0
            # Save model weights to Google Drive
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
        else:
            early_stop_counter += 1

        # --- Print progress ---
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(
                f"  Epoch {epoch:3d}/{config.NUM_EPOCHS} | "
                f"Train IoU: {train_metrics['iou']:.4f} | "
                f"Val IoU: {val_metrics['iou']:.4f} | "
                f"Best: {best_val_iou:.4f} (ep {history['best_epoch']})"
            )

        # --- Early stopping ---
        if early_stop_counter >= config.EARLY_STOP_PATIENCE:
            if verbose:
                print(f"  Early stopping at epoch {epoch} "
                      f"(no improvement for {config.EARLY_STOP_PATIENCE} epochs)")
            break

    if verbose:
        print(f"\n  Training complete. Best val IoU: {best_val_iou:.4f} "
              f"at epoch {history['best_epoch']}")

    return history
