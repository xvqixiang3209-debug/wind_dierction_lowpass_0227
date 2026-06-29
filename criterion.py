import torch
import torch.nn as nn
import torch.special as special
import xarray as xr
from pathlib import Path
import numpy as np

import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))  # models 目录
project_root = os.path.dirname(os.path.dirname(current_dir))  # 项目根目录
sys.path.insert(0, project_root) 
import config


def get_adjusting_weights():
    latitudes = torch.arange(90, -91.5, -1.5)
    latitudes_rad = torch.deg2rad(latitudes)
    weights = torch.cos(latitudes_rad)

    return weights[None, :, None].to(config.device)

class RMSE(nn.Module):
    """
    Compute root mean squared error (RMSE)
    """

    def __init__(self,
                 lat_adjusted=True):

        super(RMSE, self).__init__()

        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets):

        # Calculate the squared differences between predictions and targets
        squared_diff = (predictions - targets) ** 2

        # Adjust by latitude
        if self.lat_adjusted:
            squared_diff = self.weights.size(1) * (self.weights / torch.sum(self.weights)) * squared_diff

        # Calculate the mean squared error
        mean_squared_error = torch.nanmean(squared_diff)

        # Take the square root to get the RMSE
        rmse = torch.sqrt(mean_squared_error)

        return rmse


class MSE(nn.Module):
    """
    Compute mean squared error (MSE)
    """

    def __init__(self):

        super(MSE, self).__init__()

    def forward(self, predictions, targets):

        # Calculate the squared differences between predictions and targets
        squared_diff = (predictions - targets) ** 2

        # Calculate the mean squared error
        mean_squared_error = torch.nanmean(squared_diff)

        return mean_squared_error


class MAE(nn.Module):
    """Compute mean absolute error
    """

    def __init__(self,
                 lat_adjusted=False):

        super(MAE, self).__init__()

        self.lat_adjusted = lat_adjusted
        self.weights = get_adjusting_weights() if lat_adjusted else None

    def forward(self, predictions, targets):


        predictions = predictions.contiguous()
        targets = targets.contiguous()

        nan_mask = ~torch.isnan(targets)
        if not nan_mask.any():
            # 没有有效值时返回NaN或0
            return torch.tensor(float('nan'), device=predictions.device, requires_grad=True)

        absolute_diff = torch.abs(predictions - targets)
        if nan_mask.all():
            return torch.mean(absolute_diff)

        if self.lat_adjusted and self.weights is not None:
            weights = self.weights.to(predictions.device)
            weighted_diff = torch.where(nan_mask, absolute_diff * weights, torch.zeros_like(absolute_diff))
            valid_weights = torch.where(nan_mask, torch.ones_like(absolute_diff) * weights, torch.zeros_like(absolute_diff))
            mean_absolute_error = torch.sum(weighted_diff) / torch.sum(valid_weights)
        else:
            valid_diff = torch.where(nan_mask, absolute_diff, torch.zeros_like(absolute_diff))
            mean_absolute_error = torch.sum(valid_diff) / nan_mask.sum()

        return mean_absolute_error


import torch
PI = 3.141592653589793

def amp_loss(outputs, targets):
    B, _, T = outputs.shape
    fft_size = 1 << (2 * T - 1).bit_length()
    # print(f"amp_loss: outputs shape: {outputs.shape}, targets shape: {targets.shape}, fft_size: {fft_size}")
    
    out_fourier = torch.fft.fft(outputs, fft_size, dim=-1)
    tgt_fourier = torch.fft.fft(targets, fft_size, dim=-1)
    out_norm = torch.norm(outputs, dim=-1, keepdim=True)
    tgt_norm = torch.norm(targets, dim=-1, keepdim=True)
    # print(f"amp_loss: out_norm min: {out_norm.min().item()}, max: {out_norm.max().item()}")
    # print(f"amp_loss: tgt_norm min: {tgt_norm.min().item()}, max: {tgt_norm.max().item()}")
    
    # Check for zero norms
    if torch.any(out_norm == 0) or torch.any(tgt_norm == 0):
        print("amp_loss: WARNING: Zero norm detected! out_norm zeros: {torch.sum(out_norm == 0)}, tgt_norm zeros: {torch.sum(tgt_norm == 0)}")
    
    auto_corr = torch.fft.ifft(tgt_fourier * tgt_fourier.conj(), dim=-1).real
    auto_corr = torch.cat([auto_corr[...,-(T-1):], auto_corr[...,:T]], dim=-1)
    nac_tgt = auto_corr / (tgt_norm * tgt_norm + 1e-8)  # Add epsilon to avoid division by zero
    # print(f"amp_loss: nac_tgt min: {nac_tgt.min().item()}, max: {nac_tgt.max().item()}")
    
    cross_corr = torch.fft.ifft(tgt_fourier * out_fourier.conj(), dim=-1).real
    cross_corr = torch.cat([cross_corr[...,-(T-1):], cross_corr[...,:T]], dim=-1)
    nac_out = cross_corr / (tgt_norm * out_norm + 1e-8)  # Add epsilon
    # print(f"amp_loss: nac_out min: {nac_out.min().item()}, max: {nac_out.max().item()}")
    
    loss = torch.mean(torch.abs(nac_tgt - nac_out))
    # print(f"amp_loss: loss: {loss.item()}")
    if torch.isnan(loss):
        print("amp_loss: WARNING: NaN detected in loss!")
    return loss

def ashift_loss(outputs, targets):
    B, _, T = outputs.shape
    # print(f"ashift_loss: outputs shape: {outputs.shape}, targets shape: {targets.shape}")
    diff = outputs - targets
    # print(f"ashift_loss: diff min: {diff.min().item()}, max: {diff.max().item()}")
    if diff.abs().max() > 100:
        print("ashift_loss: WARNING: Large differences in outputs - targets!")
    
    softmax_out = torch.softmax(diff, dim=-1)
    # print(f"ashift_loss: softmax_out min: {softmax_out.min().item()}, max: {softmax_out.max().item()}")
    if torch.isnan(softmax_out).any():
        print("ashift_loss: WARNING: NaN detected in softmax output!")
    
    loss = T * torch.mean(torch.abs(1 / T - softmax_out))
    # print(f"ashift_loss: loss: {loss.item()}")
    if torch.isnan(loss):
        print("ashift_loss: WARNING: NaN detected in loss!")
    return loss

def phase_loss(outputs, targets):
    B, _, T = outputs.shape
    # print(f"phase_loss: outputs shape: {outputs.shape}, targets shape: {targets.shape}, T: {T}")
    out_fourier = torch.fft.fft(outputs, dim=-1)
    tgt_fourier = torch.fft.fft(targets, dim=-1)
    tgt_fourier_sq = (tgt_fourier.real ** 2 + tgt_fourier.imag ** 2)
    # print(f"phase_loss: tgt_fourier_sq min: {tgt_fourier_sq.min().item()}, max: {tgt_fourier_sq.max().item()}")
    
    mask = (tgt_fourier_sq > T).float()
    topk_indices = tgt_fourier_sq.topk(k=int(T**0.5), dim=-1).indices
    mask = mask.scatter_(-1, topk_indices, 1.)
    mask[...,0] = 1.
    mask = torch.where(mask > 0, 1., 0.)
    mask = mask.bool()
    not_mask = (~mask).float()
    
    mean_not_mask = torch.mean(not_mask)
    mean_mask = torch.mean(mask.float())
    # print(f"phase_loss: mean_not_mask: {mean_not_mask.item()}, mean_mask: {mean_mask.item()}")
    if mean_not_mask == 0 or mean_mask == 0:
        print("phase_loss: WARNING: Zero mean detected in mask or not_mask!")
    
    not_mask = not_mask / (mean_not_mask + 1e-8)  # Add epsilon
    mask = mask.float() / (mean_mask + 1e-8)  # Add epsilon
    # print(f"phase_loss: not_mask min: {not_mask.min().item()}, max: {not_mask.max().item()}")
    # print(f"phase_loss: mask min: {mask.min().item()}, max: {mask.max().item()}")
    
    out_fourier_sq = (torch.abs(out_fourier.real) + torch.abs(out_fourier.imag))
    zero_error = torch.abs(out_fourier) * not_mask
    zero_error = torch.where(torch.isnan(zero_error), torch.zeros_like(zero_error), zero_error)
    ae = torch.abs(out_fourier - tgt_fourier) * mask
    ae = torch.where(torch.isnan(ae), torch.zeros_like(ae), ae)
    
    # print(f"phase_loss: zero_error mean: {torch.mean(zero_error).item()}")
    # print(f"phase_loss: ae mean: {torch.mean(ae).item()}")
    
    phase_loss = (torch.mean(zero_error) + torch.mean(ae)) / (T ** .5)
    # print(f"phase_loss: loss: {phase_loss.item()}")
    if torch.isnan(phase_loss):
        print("phase_loss: WARNING: NaN detected in loss!")
    return phase_loss

def tildeq_loss(outputs, targets, alpha=0.5, gamma=0.0, beta=0.5):
    outputs = outputs.permute(0, 2, 1)
    targets = targets.permute(0, 2, 1)
    # print(f"tildeq_loss: outputs shape: {outputs.shape}, targets shape: {targets.shape}")
    # print(f"tildeq_loss: outputs min: {outputs.min().item()}, max: {outputs.max().item()}")
    # print(f"tildeq_loss: targets min: {targets.min().item()}, max: {targets.max().item()}")
    # print(f"tildeq_loss: alpha: {alpha}, gamma: {gamma}, beta: {beta}")
    
    assert not torch.isnan(outputs).any(), "NaN value detected!"
    assert not torch.isinf(outputs).any(), "Inf value detected!"
    B, _, T = outputs.shape
    
    l_ashift = ashift_loss(outputs, targets)
    l_amp = amp_loss(outputs, targets)
    l_phase = phase_loss(outputs, targets)
    # print(f"tildeq_loss: l_ashift: {l_ashift.item()}, l_amp: {l_amp.item()}, l_phase: {l_phase.item()}")
    
    loss = alpha * l_ashift + (1 - alpha) * l_phase + gamma * l_amp
    # print(f"tildeq_loss: final loss: {loss.item()}")
    
    assert loss == loss, "Loss NaN!"
    return loss


class TildeQLoss(nn.Module):
    """
    TildeQ Loss wrapper class
    """
    
    def __init__(self, alpha=0.5, gamma=0.01, beta=0.5):
        super(TildeQLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.beta = beta
    
    def forward(self, outputs, targets):
        """
        outputs: Tensor of shape (B, F, T)
        targets: Tensor of shape (B, F, T)
        where B is batch size, T is time steps, and F is features.
        """
        outputs = outputs.permute(0, 2, 1)
        targets = targets.permute(0, 2, 1)
        return tildeq_loss(outputs, targets, alpha=self.alpha, gamma=self.gamma, beta=self.beta)


if __name__ == "__main__":

    outputs = torch.randn(64, 6, 72)
    targets = torch.randn(64, 6, 72)
    loss = tildeq_loss(outputs, targets)
    print(f"TildeQ Loss: {loss.item()}")
