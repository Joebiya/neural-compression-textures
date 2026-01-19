import torch
import torch.nn as nn
from .coordinate_utils import convert_coordinate_start


class FeatureGrid(nn.Module):
    """
    Standard Feature Grid using hardware-like Bilinear Interpolation.
    Aligned with NVIDIA NTC architecture.
    """
    def __init__(self, channels, h, w, quantization, circular=False):
        super().__init__()
        self.h = h
        self.w = w
        self.channels = channels
        self.quantization = quantization
        self.n_quant_bins = 2**quantization
        self.quant_left = -(self.n_quant_bins-1) / (2*self.n_quant_bins)
        self.quant_right = (self.n_quant_bins) / (2*self.n_quant_bins)
        self.circular = circular

        # Initialize grid with uniform distribution based on quantization range
        # quant_range = 1.0 / (2^quantization)
        quant_range = 1.0 / self.n_quant_bins
        self.grid = nn.Parameter(
            torch.empty(1, channels, h, w).uniform_(-quant_range / 2, quant_range / 2)
        )

    def simulate_quantization(self):
        # Quantization Aware Training using STE (Straight-Through Estimator)
        # noise = (rand - 0.5) / bins, use detach() for proper STE gradient propagation
        noise = ((torch.rand_like(self.grid) - 0.5) / self.n_quant_bins).detach()
        return self.grid + noise

    @torch.no_grad()
    def quantize_grid_and_freeze(self):
        bin_edges = torch.linspace(self.quant_left, self.quant_right, steps=self.n_quant_bins+1, device=self.grid.device)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        bin_indices = torch.bucketize(self.grid, bin_edges, right=True) - 1
        bin_indices.clamp_(0, self.n_quant_bins - 1) 

        self.grid.data = bin_centers[bin_indices]
        self.grid.requires_grad_(False)

    @torch.no_grad()
    def clamp_values(self):
        self.grid.data.clamp_(self.quant_left, self.quant_right)

    def forward(self, coordinate_start, h, w, stride, support_resolution_h, support_resolution_w, quantize=False):
        # Calculate scaling factors
        scale_factor_h = support_resolution_h / self.h
        scale_factor_w = support_resolution_w / self.w
        
        offset_h = (support_resolution_h-1) / 2
        offset_w = (support_resolution_w-1) / 2
        
        # Get coordinates
        full_x, full_y = convert_coordinate_start(coordinate_start, h, w, stride=stride, flatten_sequence=False)
        
        if self.circular:
            # Normalize to [-1, 1] range handling tiling
            full_x = ((full_x % support_resolution_w) - offset_w) / offset_w
            full_y = ((full_y % support_resolution_h) - offset_h) / offset_h
        else:
            full_x = (full_x - offset_w) / offset_w
            full_y = (full_y - offset_h) / offset_h

        full_coordinates = torch.cat((full_y, full_x), dim=-1)

        full_coordinates = full_coordinates.to(device=self.grid.device, dtype=self.grid.dtype)

        if quantize:
            grid = self.simulate_quantization()
        else:
            grid = self.grid
        
        # Determine padding mode based on circular setting
        padding_mode = 'reflection' if self.circular else 'border'
            
        # Standard Bilinear Interpolation
        sampled_features = torch.nn.functional.grid_sample(
            grid.expand([full_coordinates.shape[0], -1, -1, -1]), 
            full_coordinates, 
            mode='bilinear', 
            padding_mode=padding_mode, 
            align_corners=True
        )

        return sampled_features