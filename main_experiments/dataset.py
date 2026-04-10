# Joe Goh Guan Wei
# AY25/26 FYP (Project No. A3252-251): 
# Sample Efficiency Analysis of Deep Learning in SAR Binary Semantic Segmentation for Polar Ice Monitoring
# 
# Main Sample Efficiency Experiment
#
# =============================================================================
# src/dataset.py
# =============================================================================
# Handles loading the SI-STSAR-7 dataset and converting it from 7-class
# sea ice classification to binary (ice vs water) segmentation.
#
# SI-STSAR-7 structure (actual files on disk):
#   - Each class has one .npy file (e.g. OW_6s.npy, NI_6s.npy, ...)
#   - Each .npy file is a numpy array of shape (N, 6, 32, 32, 2):
#       N  = number of samples for that class
#       6  = time steps (consecutive SAR scenes)
#       32 = spatial height
#       32 = spatial width
#       2  = polarisation channels (HH index 0, HV index 1)
#
# only used time_step=1 (the most recent scene) by default, giving
# input shape (N, 2, 32, 32) — 2 channels, 32x32 spatial.
# =============================================================================

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold


def load_class_samples(data_dir, class_name, time_step=1):
    """
    Load all samples for a single ice class from its .npy file.

    Args:
        data_dir   (str): Path to the folder containing SI-STSAR-7 .npy files.
        class_name (str): One of: "OW", "NI", "GI", "GWI", "ThinFI", "MedFI", "ThickFI"
        time_step  (int): How many consecutive time steps to use (1 to 6).
                          Default=1: use only the most recent SAR scene.
                          This keeps input shape (2, 32, 32) — HH + HV.

    Returns:
        samples (np.ndarray): Shape (N, 2, 32, 32) — N patches, 2 channels, 32x32 spatial
    """
    npy_path = os.path.join(data_dir, f"{class_name}_6s.npy")

    if not os.path.exists(npy_path):
        raise FileNotFoundError(
            f"Could not find: {npy_path}\n"
            f"Make sure the SI-STSAR-7 .npy files are in: {data_dir}\n"
            f"Expected filename format: OW_6s.npy, NI_6s.npy, etc."
        )

    print(f"  Loading {class_name}_6s.npy ...")
    arr = np.load(npy_path)  # Expected shape: (N, 6, 32, 32, 2)

    # --- Shape validation and handling ---
    # Print the raw shape so we can debug if needed
    print(f"    Raw array shape: {arr.shape}")

    if arr.ndim == 5:
        # Standard SI-STSAR-7 format: (N, T, H, W, C) = (N, 6, 32, 32, 2)
        N, T, H, W, C = arr.shape

        # Select the last `time_step` time steps (most recent SAR scenes)
        arr = arr[:, -time_step:, :, :, :]      # (N, time_step, H, W, C)

        # Rearrange to PyTorch format: (N, C*time_step, H, W)
        # For time_step=1: (N, 1, 32, 32, 2) -> (N, 2, 32, 32)
        arr = arr.transpose(0, 1, 4, 2, 3)      # (N, T, C, H, W)
        arr = arr.reshape(N, time_step * C, H, W)  # (N, T*C, H, W)

    elif arr.ndim == 4:
        # Possible alternate format: (N, H, W, C) — no time dimension
        N, H, W, C = arr.shape
        arr = arr.transpose(0, 3, 1, 2)          # (N, C, H, W)

    elif arr.ndim == 3:
        # Possible alternate format: (N, C, H*W) — flattened spatial
        # Attempt to reshape assuming 32x32 patches
        N, C, HW = arr.shape
        if HW == 1024:  # 32*32
            arr = arr.reshape(N, C, 32, 32)
        else:
            raise ValueError(
                f"Unexpected 3D array shape {arr.shape} in {npy_path}. "
                f"Please check the file format."
            )
    else:
        raise ValueError(
            f"Unexpected array shape {arr.shape} in {npy_path}. "
            f"Expected 5D (N, T, H, W, C) or 4D (N, H, W, C)."
        )

    result = arr.astype(np.float32)
    print(f"    Processed shape: {result.shape}  ✓")
    return result  # Shape: (N, 2, 32, 32)


def normalise_samples(samples):
    """
    Normalise SAR backscatter values to zero mean, unit variance (per channel).
    This is important because HH and HV have different dynamic ranges.

    Args:
        samples (np.ndarray): Shape (N, C, H, W)

    Returns:
        normalised (np.ndarray): Same shape, normalised per channel
    """
    # Compute mean and std over N, H, W dimensions (axis 0, 2, 3) for each channel
    mean = samples.mean(axis=(0, 2, 3), keepdims=True)  # Shape: (1, C, 1, 1)
    std  = samples.std(axis=(0, 2, 3), keepdims=True)   # Shape: (1, C, 1, 1)
    std  = np.where(std == 0, 1.0, std)                 # Avoid division by zero
    return (samples - mean) / std


class SISTSARBinaryDataset(Dataset):
    """
    PyTorch Dataset for binary (ice vs water) segmentation using SI-STSAR-7.

    Each sample returns:
        image (torch.Tensor): Shape (2, 32, 32) — HH and HV SAR channels
        mask  (torch.Tensor): Shape (1, 32, 32) — binary label (0=water, 1=ice)

    The mask is a patch-level label broadcast to a full 32x32 mask.
    Since SI-STSAR-7 provides patch-level (not pixel-level) labels,
    each 32x32 patch is assumed to be uniformly the labelled class.
    This is consistent with how the original dataset was constructed
    (patches were sampled from homogeneous regions of the CIS ice chart).
    """

    def __init__(self, images, labels, transform=None):
        """
        Args:
            images    (np.ndarray): Shape (N, 2, 32, 32)
            labels    (np.ndarray): Shape (N,) — binary labels (0 or 1)
            transform: Optional augmentation transform (applied to image only)
        """
        self.images    = torch.tensor(images, dtype=torch.float32)
        self.labels    = torch.tensor(labels, dtype=torch.float32)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]   # Shape: (2, 32, 32)
        label = self.labels[idx]   # Scalar: 0.0 or 1.0

        if self.transform:
            image = self.transform(image)

        # Broadcast the patch-level label to a full 32x32 spatial mask
        # This is what the segmentation model will predict against
        mask = label.expand(1, 32, 32)   # Shape: (1, 32, 32)

        return image, mask


def build_binary_dataset(data_dir, class_names, binary_map, time_step=1,
                          max_samples_per_class=None):
    """
    Load all classes, apply binary remapping, normalise, and return a
    single combined dataset ready for training.

    Args:
        data_dir            (str):  Path to SI-STSAR-7 data folder
        class_names         (list): List of class name strings
        binary_map          (dict): Maps original class index to binary label
        time_step           (int):  Time steps to use (default: 1)
        max_samples_per_class (int): Cap samples per class (useful for small
                                     dataset sizes like 5 or 20 scenes).
                                     None = use all available samples.

    Returns:
        dataset (SISTSARBinaryDataset): Combined dataset
        class_counts (dict): Number of samples per binary class
    """
    all_images = []
    all_labels = []

    for class_idx, class_name in enumerate(class_names):
        binary_label = binary_map[class_idx]

        print(f"Loading class {class_name} (→ binary label {binary_label}) ...")
        samples = load_class_samples(data_dir, class_name, time_step)

        # Optionally cap the number of samples (for controlled dataset sizes)
        if max_samples_per_class is not None:
            samples = samples[:max_samples_per_class]

        labels = np.full(len(samples), binary_label, dtype=np.float32)

        all_images.append(samples)
        all_labels.append(labels)
        print(f"  Loaded {len(samples):,} samples for {class_name}")

    # Concatenate all classes into one array
    all_images = np.concatenate(all_images, axis=0)  # (N_total, 2, 32, 32)
    all_labels = np.concatenate(all_labels, axis=0)  # (N_total,)

    # Normalise the SAR values
    print("\nNormalising SAR backscatter values ...")
    all_images = normalise_samples(all_images)

    # Count class distribution
    n_water = int((all_labels == 0).sum())
    n_ice   = int((all_labels == 1).sum())
    class_counts = {"water": n_water, "ice": n_ice}
    print(f"Dataset built: {len(all_images):,} total samples")
    print(f"  Water (0): {n_water:,} | Ice (1): {n_ice:,}")
    print(f"  Class balance: {n_water / len(all_labels) * 100:.1f}% water, "
          f"{n_ice / len(all_labels) * 100:.1f}% ice")

    dataset = SISTSARBinaryDataset(all_images, all_labels)
    return dataset, class_counts


def get_kfold_dataloaders(dataset, n_folds, fold_idx, batch_size, seed=42,
                          num_workers=4):
    """
    Split a dataset into train/validation DataLoaders for one fold of K-Fold CV.

    Args:
        dataset    (Dataset): The full dataset to split
        n_folds    (int):     Total number of folds (e.g. 3)
        fold_idx   (int):     Which fold to use as validation (0 to n_folds-1)
        batch_size (int):     Batch size for DataLoader
        seed       (int):     Random seed for reproducibility
        num_workers (int):    Number of parallel data loading workers

    Returns:
        train_loader (DataLoader): Training data
        val_loader   (DataLoader): Validation data
        train_size   (int):        Number of training samples
        val_size     (int):        Number of validation samples
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    indices = list(range(len(dataset)))
    splits  = list(kf.split(indices))

    train_idx, val_idx = splits[fold_idx]

    train_subset = Subset(dataset, train_idx)
    val_subset   = Subset(dataset, val_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, len(train_idx), len(val_idx)


def get_scene_subset(dataset, n_scenes, samples_per_scene=100, seed=42):
    """
    Simulate a 'dataset size' experiment by selecting a limited number of
    scenes worth of data.

    Since SI-STSAR-7 is patch-based (not scene-based), we approximate
    'N scenes' as N * samples_per_scene total patches, sampled randomly.

    Args:
        dataset          (Dataset): Full dataset
        n_scenes         (int):     Target number of scenes (5, 20, 50, 200)
        samples_per_scene (int):    Approximate patches per scene (default: 100)
        seed             (int):     Random seed

    Returns:
        subset (Subset): Reduced dataset
    """
    np.random.seed(seed)
    total_samples = n_scenes * samples_per_scene
    total_available = len(dataset)

    if total_samples >= total_available:
        # use everything if want more than avail
        return dataset

    # Randomly sample without replacement
    selected_idx = np.random.choice(total_available, size=total_samples, replace=False)
    return Subset(dataset, selected_idx.tolist())
