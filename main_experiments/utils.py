# Joe Goh Guan Wei
# AY25/26 FYP (Project No. A3252-251): 
# Sample Efficiency Analysis of Deep Learning in SAR Binary Semantic Segmentation for Polar Ice Monitoring
# 
# Main Sample Efficiency Experiment
#
# =============================================================================
# src/utils.py
# =============================================================================
# Utility functions used across all notebooks:
#   - Random seed fixing for reproducibility
#   - Saving/loading experiment results to CSV
#   - Visualisation helpers (learning curves, prediction maps)
# =============================================================================

import os
import random
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed=42):
    """
    Fix all random seeds for full reproducibility.
    Call this at the top of every notebook and before every experiment run.

    Args:
        seed (int): Random seed (default: 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Makes CUDA operations deterministic (slightly slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ["PYTHONHASHSEED"]       = str(seed)


# =============================================================================
# Results Saving
# =============================================================================

def save_run_result(metrics_dir, run_result):
    """
    Append one experiment run's results to the master CSV log.

    Args:
        metrics_dir (str): Path to results/metrics/ folder
        run_result  (dict): Must contain keys:
            "architecture", "dataset_size", "fold",
            "val_iou", "val_dice", "val_f1", "best_epoch"
    """
    os.makedirs(metrics_dir, exist_ok=True)
    results_path = os.path.join(metrics_dir, "all_results.csv")

    # Create new DataFrame row
    df_new = pd.DataFrame([run_result])

    if os.path.exists(results_path):
        # Append to existing file
        df_existing = pd.read_csv(results_path)
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = df_new

    df.to_csv(results_path, index=False)


def load_results(metrics_dir):
    """
    Load the master results CSV.

    Returns:
        df (pd.DataFrame): All experiment results, or empty DataFrame if none
    """
    results_path = os.path.join(metrics_dir, "all_results.csv")
    if os.path.exists(results_path):
        return pd.read_csv(results_path)
    else:
        print("No results file found yet.")
        return pd.DataFrame()


def summarise_results(df):
    """
    Compute mean ± std IoU, Dice, F1 per architecture × dataset size
    (averaged over the 5 CV folds).

    Args:
        df (pd.DataFrame): Raw results with one row per run

    Returns:
        summary (pd.DataFrame): Aggregated statistics
    """
    summary = df.groupby(["architecture", "dataset_size"]).agg(
        mean_iou  =("val_iou",  "mean"),
        std_iou   =("val_iou",  "std"),
        mean_dice =("val_dice", "mean"),
        std_dice  =("val_dice", "std"),
        mean_f1   =("val_f1",   "mean"),
        std_f1    =("val_f1",   "std"),
    ).reset_index()
    return summary


# =============================================================================
# Visualisation
# =============================================================================

ARCH_COLORS = {
    "unet":        "#1B6CA8",
    "segnet":      "#E74C3C",
    "deeplabv3plus": "#2ECC71"
}

ARCH_LABELS = {
    "unet":          "U-Net",
    "segnet":        "SegNet",
    "deeplabv3plus": "DeepLabv3+"
}


def plot_learning_curves(history, title="", save_path=None):
    """
    Plot training and validation IoU and loss curves for one experiment run.

    Args:
        history   (dict): Output from train.run_experiment()
        title     (str):  Plot title
        save_path (str):  If provided, save figure to this path
    """
    epochs = range(1, len(history["train_iou"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # --- IoU curves ---
    ax1.plot(epochs, history["train_iou"], label="Train IoU",
             color="#1B6CA8", linewidth=2)
    ax1.plot(epochs, history["val_iou"],   label="Val IoU",
             color="#E74C3C", linewidth=2, linestyle="--")
    ax1.axhline(y=0.85, color="green", linestyle=":", linewidth=1.5,
                label="Target (85% IoU)")
    ax1.axvline(x=history["best_epoch"], color="orange", linestyle=":",
                linewidth=1.5, label=f"Best epoch ({history['best_epoch']})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("IoU")
    ax1.set_title(f"IoU — {title}")
    ax1.legend()
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)

    # --- Loss curves ---
    ax2.plot(epochs, history["train_loss"], label="Train Loss",
             color="#1B6CA8", linewidth=2)
    ax2.plot(epochs, history["val_loss"],   label="Val Loss",
             color="#E74C3C", linewidth=2, linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss (BCE + Dice)")
    ax2.set_title(f"Loss — {title}")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.show()


def plot_sample_efficiency_curves(summary_df, metric="mean_iou",
                                   std_col="std_iou", save_path=None,
                                   metric_label="IoU"):
    """
    The main result plot: performance vs dataset size for all 3 architectures.
    This is the key figure for your FYP thesis and demonstration.

    Args:
        summary_df   (pd.DataFrame): Output from summarise_results()
        metric       (str):          Column name for the mean metric to plot
        std_col      (str):          Column name for the std metric
        save_path    (str):          If provided, save figure to this path
        metric_label (str):          Human-readable metric name for axis/title
                                     labels (e.g. "IoU", "Dice")
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    architectures = summary_df["architecture"].unique()

    for arch in architectures:
        arch_data = summary_df[summary_df["architecture"] == arch].sort_values(
            "dataset_size"
        )
        color = ARCH_COLORS.get(arch, "grey")
        label = ARCH_LABELS.get(arch, arch)

        # Plot mean line with error band (± 1 std)
        ax.plot(
            arch_data["dataset_size"],
            arch_data[metric],
            marker="o", markersize=8,
            color=color, linewidth=2.5, label=label
        )
        ax.fill_between(
            arch_data["dataset_size"],
            arch_data[metric] - arch_data[std_col],
            arch_data[metric] + arch_data[std_col],
            alpha=0.15, color=color
        )

    # Mark the 85% operational threshold
    ax.axhline(y=0.85, color="black", linestyle="--", linewidth=1.5,
               label=f"Operational threshold ({metric_label} = 0.85)")

    ax.set_xlabel("Number of Training Scenes", fontsize=13)
    ax.set_ylabel(f"Mean {metric_label} (\u00b1 std, 5-fold CV)", fontsize=13)
    ax.set_title(f"Sample Efficiency: {metric_label} vs Dataset Size\n"
                 "Hudson Bay Sea Ice Binary Semantic Segmentation", fontsize=14)
    ax.set_xscale("log")  # Log scale helps visualise the low-data regime
    ax.set_xticks([5, 10, 20, 50, 100, 200])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.show()


def visualise_predictions(model, dataset, device, n_samples=4,
                           threshold=0.5, save_path=None):
    """
    Show side-by-side: SAR input | Ground truth mask | Model prediction.
    Useful for qualitative analysis during the demonstration.

    Args:
        model     (nn.Module): Trained model
        dataset   (Dataset):   Dataset to sample from
        device    (str):       "cuda" or "cpu"
        n_samples (int):       Number of examples to show
        threshold (float):     Binarisation threshold
        save_path (str):       If provided, save figure to this path
    """
    model.eval()
    model = model.to(device)

    indices = np.random.choice(len(dataset), n_samples, replace=False)

    fig, axes = plt.subplots(n_samples, 3, figsize=(10, 3 * n_samples))
    if n_samples == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["SAR Input (HH channel)", "Ground Truth Mask", "Model Prediction"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")

    for row, idx in enumerate(indices):
        image, mask = dataset[idx]  # image: (2,32,32), mask: (1,32,32)

        # Run model prediction
        with torch.no_grad():
            pred = model(image.unsqueeze(0).to(device))  # (1,1,32,32)
            pred_binary = (torch.sigmoid(pred) > threshold).float()

        # --- Plot HH channel (index 0) ---
        axes[row, 0].imshow(image[0].numpy(), cmap="gray")
        axes[row, 0].axis("off")

        # --- Plot ground truth ---
        gt = mask[0].numpy()
        axes[row, 1].imshow(gt, cmap="Blues", vmin=0, vmax=1)
        axes[row, 1].axis("off")

        # --- Plot prediction ---
        pred_np = pred_binary[0, 0].cpu().numpy()
        axes[row, 2].imshow(pred_np, cmap="Blues", vmin=0, vmax=1)
        axes[row, 2].axis("off")

    # Add legend
    water_patch = mpatches.Patch(color="#AED6F1", label="Water (0)")
    ice_patch   = mpatches.Patch(color="#1B4F72", label="Ice (1)")
    fig.legend(handles=[water_patch, ice_patch],
               loc="lower center", ncol=2, fontsize=10)

    plt.suptitle("Prediction Visualisation", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.show()
