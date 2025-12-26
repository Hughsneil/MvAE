import torch
import torch.nn as nn

def multi_view_loss(x1, x2, x1_recon, x2_recon, logits, labels, alpha, beta):
    """Multi-view model loss (reconstruction + classification)"""
    recon_loss = nn.MSELoss()(x1_recon, x1) + nn.MSELoss()(x2_recon, x2)
    classification_loss = nn.CrossEntropyLoss()(logits, labels)
    return alpha * recon_loss + beta * classification_loss

def single_view_loss(x, x_recon, logits, labels, alpha, beta):
    """Single-view model loss (reconstruction + classification)"""
    recon_loss = nn.MSELoss()(x_recon, x)
    classification_loss = nn.CrossEntropyLoss()(logits, labels)
    return alpha * recon_loss + beta * classification_loss