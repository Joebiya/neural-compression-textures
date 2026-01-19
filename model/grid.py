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
        self.n_quant_bins = 2**quantization
        self.quant_left = -(self.n_quant_bins-1) / (2*self.n_quant_bins)
        self.quant_right = (self.n_quant_bins) / (2*self.n_quant_bins)
        self.circular = circular

        # Initialize grid with small random values
        self.grid = nn.Parameter(torch.randn(1, channels, h, w) * 0.01)

    def simulate_quantization(self):
        # Quantization Aware Training (adding noise)
        uniform = (torch.rand_like(self.grid) / self.n_quant_bins) - 1/(2*self.n_quant_bins)
        return self.grid + uniform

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

        full_coordinates = torch.cat((full_y, full_x), dim=-1) # Grid sample expects (y, x) or (x, y)? 
        # PyTorch grid_sample expects (x, y) in range [-1, 1].
        # The previous implementation cat(full_y, full_x) implies (y, x). 
        # Let's verify standard convention: (N, H, W, 2) where last dim is (x, y).
        # Assuming convert_coordinate_start returns (y, x) or (x, y)? 
        # Based on previous code: full_coordinates = torch.cat((full_y, full_x), dim=-1)
        # Standard grid_sample is (x, y). 
        # I will preserve the original logic assuming full_x is actually x.
        
        # Correction: Based on convert_coordinate_start logic:
        # full_x actually contains Y coordinates (Row indices)
        # full_y actually contains X coordinates (Column indices)
        # grid_sample expects (x, y).
        full_coordinates = torch.cat((full_y, full_x), dim=-1)

        full_coordinates = full_coordinates.to(device=self.grid.device, dtype=self.grid.dtype)

        if quantize:
            grid = self.simulate_quantization()
        else:
            grid = self.grid
            
        # Standard Bilinear Interpolation
        sampled_features = torch.nn.functional.grid_sample(
            grid.expand([full_coordinates.shape[0], -1, -1, -1]), 
            full_coordinates, 
            mode='bilinear', 
            padding_mode='border', 
            align_corners=True
        )

        return sampled_features