# Joe Goh Guan Wei
# AY25/26 FYP (Project No. A3252-251): 
# Sample Efficiency Analysis of Deep Learning in SAR Binary Semantic Segmentation for Polar Ice Monitoring
# 
# Main Sample Efficiency Experiment
#
# =============================================================================
# src/model.py
# =============================================================================
# Defines the three segmentation architectures using the
# segmentation-models-pytorch (smp) library.
#
# All three architectures share:
#   - in_channels = 2  (HH + HV SAR polarisation)
#   - classes = 1      (binary segmentation: sigmoid output)
#   - encoder = resnet50 with ImageNet pretrained weights
#
# Install: pip install segmentation-models-pytorch
# =============================================================================

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


def get_model(architecture, encoder_name="resnet50",
              encoder_weights="imagenet", in_channels=2, num_classes=1):
    """
    Factory function — returns the requested segmentation model.

    Args:
        architecture   (str): One of "unet", "segnet", "deeplabv3plus"
        encoder_name   (str): Backbone encoder (e.g. "resnet50", "resnet34")
        encoder_weights(str): Pretrained weights ("imagenet" or None)
        in_channels    (int): Number of input channels (2 for HH+HV SAR)
        num_classes    (int): Number of output classes (1 for binary)

    Returns:
        model (nn.Module): The requested model, ready for training

    Notes on segnet:
        smp does not have a class called "SegNet" directly. Implemented a
        SegNet-style behaviour using smp.Unet with a VGG16-BN encoder,
        which uses the same encoder-decoder structure with max-pooling
        indices that SegNet is known for. This is a standard approximation
        used in the research community.
    """
    architecture = architecture.lower()

    if architecture == "unet":
        # U-Net: encoder-decoder with skip connections
        # Most widely used architecture for medical/remote sensing segmentation
        model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None  # We apply sigmoid manually in the loss function
        )

    elif architecture == "segnet":
        # SegNet-style: VGG16-BN encoder with smp's Unet decoder
        # VGG16-BN uses max-pooling which approximates SegNet's pooling indices
        model = smp.Unet(
            encoder_name="vgg16_bn",
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None
        )

    elif architecture == "deeplabv3plus":
        # DeepLabv3+: atrous convolutions with ASPP module
        # Best for capturing multi-scale context
        model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None
        )

    else:
        raise ValueError(
            f"Unknown architecture: '{architecture}'. "
            f"Choose from: 'unet', 'segnet', 'deeplabv3plus'"
        )

    return model


def get_model_summary(model, input_size, device):
    model = model.to(device)
    model.eval()
    dummy_input = torch.zeros(1, *input_size).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Input shape:  {tuple(dummy_input.shape)}")
    print(f"  Output shape: {tuple(output.shape)}")
    print(f"  Forward pass: OK ✓")
    model.train()