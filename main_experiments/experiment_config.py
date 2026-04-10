# Joe Goh Guan Wei
# AY25/26 FYP (Project No. A3252-251): 
# Sample Efficiency Analysis of Deep Learning in SAR Binary Semantic Segmentation for Polar Ice Monitoring
# 
# Main Sample Efficiency Experiment
#
# =============================================================================
# configs/experiment_config.py
# =============================================================================
# ALL hyperparameters and settings for the FYP experiments are defined here.
# To change any setting, edit this file — no edits in the
# src/ files or notebooks directly for standard experiment changes.
#
# Notebooks were ran on Google Colab Pro+ (A100 GPU, background runtime)
# =============================================================================

# -----------------------------------------------------------------------------
# PATHS — Update DRIVE_ROOT accordingly
# -----------------------------------------------------------------------------
DRIVE_ROOT = "(your file path here)" # update accordingly
DATA_DIR       = f"{DRIVE_ROOT}/data"
RESULTS_DIR    = f"{DRIVE_ROOT}/results"
CHECKPOINT_DIR = f"{RESULTS_DIR}/checkpoints"
METRICS_DIR    = f"{RESULTS_DIR}/metrics"
FIGURES_DIR    = f"{RESULTS_DIR}/figures"

# -----------------------------------------------------------------------------
# DATASET — SI-STSAR-7 class names and binary remapping
# -----------------------------------------------------------------------------
# The 7 original classes in SI-STSAR-7
CLASS_NAMES = ["OW", "NI", "GI", "GWI", "ThinFI", "MedFI", "ThickFI"]

# Binary remapping: 0 = Open Water (OW only), 1 = Ice (all other classes)
# Key = original class index (0-based), Value = binary label
BINARY_MAP = {
    0: 0,  # OW (Open Water)  --> 0 (Water)
    1: 1,  # NI (New Ice)     --> 1 (Ice)
    2: 1,  # GI (Grey Ice)    --> 1 (Ice)
    3: 1,  # GWI              --> 1 (Ice)
    4: 1,  # ThinFI           --> 1 (Ice)
    5: 1,  # MedFI            --> 1 (Ice)
    6: 1,  # ThickFI          --> 1 (Ice)
}

# Use only 1 time-step (the most recent SAR scene) out of the 6 available.
# This simplifies the input for U-Net/SegNet/DeepLabv3+ which expect 2D spatial inputs.
# Each sample shape becomes: (2, 32, 32) — 2 polarisation channels (HH, HV)
TIME_STEP = 1   # Options: 1 to 6

# -----------------------------------------------------------------------------
# EXPERIMENT DESIGN
# -----------------------------------------------------------------------------
# The 6 dataset sizes (number of scenes worth of patches per experiment)
DATASET_SIZES = [5, 10, 20, 50, 100, 200]

# The 3 architectures to compare
ARCHITECTURES = ["unet", "segnet", "deeplabv3plus"]

# Number of cross-validation folds
# Total runs: 6 sizes × 3 architectures × 5 folds = 90 runs
N_FOLDS = 5

# Random seed — fixed for reproducibility across all runs
RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# MODEL SETTINGS
# -----------------------------------------------------------------------------
# Encoder backbone for U-Net and DeepLabv3+
ENCODER_NAME    = "resnet50"

# Use ImageNet pretrained weights for the encoder backbone.
# Even though SAR ≠ optical, pretrained encoders still help with
# low-level feature extraction (edges, textures) and converge faster.
ENCODER_WEIGHTS = "imagenet"

# Number of input channels: 2 (HH polarisation + HV polarisation)
IN_CHANNELS = 2

# Number of output classes: 1 (binary segmentation uses sigmoid, not softmax)
NUM_CLASSES = 1

# -----------------------------------------------------------------------------
# TRAINING HYPERPARAMETERS
# -----------------------------------------------------------------------------
BATCH_SIZE    = 256

# Early stopping will kick in before 100 if the model converges.
NUM_EPOCHS    = 100     

LEARNING_RATE = 1e-4    # Adam optimiser learning rate
WEIGHT_DECAY  = 1e-5    # L2 regularisation to prevent overfitting

# Learning rate scheduler — reduce LR when validation IoU plateaus
LR_PATIENCE   = 10      # Slightly more patient given longer training
LR_FACTOR     = 0.5     # Multiply LR by this factor when reducing

# Early stopping — stop training if val IoU doesn't improve
EARLY_STOP_PATIENCE = 20

# Loss function: combined Binary Cross Entropy + Dice Loss
# works well for imbalanced segmentation tasks
LOSS_FUNCTION = "bce_dice"

NUM_WORKERS = 4         

# -----------------------------------------------------------------------------
# EVALUATION
# -----------------------------------------------------------------------------
# Threshold for converting sigmoid output probability to binary prediction
# Pixels with probability > THRESHOLD are classified as Ice (1)
THRESHOLD = 0.5

# Operational reliability target
TARGET_IOU = 0.85

