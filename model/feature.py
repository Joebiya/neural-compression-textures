import torch
import torch.nn as nn
from model.grid import FeatureGrid
from omegaconf import DictConfig
import math


class FeatureLevel(nn.Module):
    def __init__(self, channels, h, w, quantization, lod, circular=False):
        super().__init__()
        # Single grid per level (NTC alignment)
        self.grid = FeatureGrid(channels, h, w, quantization, circular)
        self.lod = lod

    def quantize_grid_and_freeze(self):
        self.grid.quantize_grid_and_freeze()

    def clamp_values(self):
        self.grid.clamp_values()

    def forward(self, coordinate_start, h, w, stride, resolution, quantize=False):
        return self.grid(coordinate_start, h, w, stride, resolution, resolution, quantize=quantize)


class Features(nn.Module):
    def __init__(self, feature_config: DictConfig):
        super().__init__()
        self.resolution = feature_config.resolution
        self.circular = feature_config.circular
        self.feature_levels = nn.ModuleList()

        self.lod_levels = int(math.log2(self.resolution))
        self.lod_offset = self.lod_levels / 2
        self.lod_scale = 2 / self.lod_offset
        self.lod_to_resolution = {i: self.resolution // (2 ** i) for i in range(self.lod_levels+1)}
        
        lod_check = [False for i in range(self.lod_levels+1)]
        self.lod_to_feature_level = {}
        self.resolution_to_stride = {}
        
        for feature_idx, level in enumerate(feature_config.feature_levels):
            feature_module = FeatureLevel(
                channels=level.grid.channels, # Use 'grid' config
                h=level.grid.h,
                w=level.grid.w,
                quantization=level.quantization,
                circular=self.circular,
                lod=level.lod,
            )
            self.feature_levels.append(feature_module)
            
            for lod_idx, lod in enumerate(level.lod):
                lod_check[lod] = True
                self.lod_to_feature_level[lod] = feature_idx
                resolution = self.lod_to_resolution[lod]
                # Stride logic might need adjustment if logic changed, but keeping as is for now
                self.resolution_to_stride[resolution] = int(2**(lod_idx+(0 if feature_idx == 0 else 1)))

        assert all(lod_check), f"all lod levels must be present in config for resolution {self.resolution}"

        # Removed Positional Encoding

    def quantize_grid_and_freeze(self):
        for feature_level in self.feature_levels:
            feature_level.quantize_grid_and_freeze()

    def clamp_values(self):
        for feature_level in self.feature_levels:
            feature_level.clamp_values()

    def forward(self, coordinate_start, h, w, lod, quantize=False):
        if lod in self.lod_to_feature_level:
            feature_module_idx = self.lod_to_feature_level[lod]
            feature_module = self.feature_levels[feature_module_idx]
            
            resolution = self.lod_to_resolution[lod]
            stride = self.resolution_to_stride[resolution]
            
            # 1. Sample Grid Features
            grid_features = feature_module(coordinate_start, h, w, 1, resolution, quantize=quantize)
            
            # 2. Add LOD Feature (Optional in theory, but useful for MLP to know context)
            lod_features = torch.ones(grid_features.shape[0], 1, grid_features.shape[2], grid_features.shape[3], device=grid_features.device) * (lod-self.lod_offset) / self.lod_scale
            
            # 3. Concatenate (No Positional Encoding)
            features = torch.cat([grid_features, lod_features], dim=1)
        else:
            raise ValueError(f"lod {lod} not found in feature levels")
        return features