import torch
import torch.nn as nn
from model.feature import Features
from model.mlp import MLP
from omegaconf import DictConfig
from torchvision.utils import make_grid


class Model(nn.Module):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.mlp = MLP(config.in_channels, config.hidden_channels, config.num_layers, config.out_channels)
        self.features = Features(config.features)
        mean = torch.randn(config.out_channels)
        std = torch.randn(config.out_channels)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.splits = None

    def quantize_grid_and_freeze(self):
        self.features.quantize_grid_and_freeze()

    def clamp_values(self):
        self.features.clamp_values()

    def forward(self, coordinates, h, w, lod, quantize=False):
        features = self.features(coordinates, h, w, lod, quantize=quantize)
        return self.mlp(features)

    @torch.no_grad()
    def inference(self, coordinates, h, w, lod):
        assert coordinates.shape[0] == 1
        features = self.features(coordinates, h, w, lod, quantize=False)
        material = self.mlp(features)
        return self.make_grid(material[0])

    def denormalize(self, tensor):
        # Handle batched (B, C, H, W) and unbatched (C, H, W) tensors
        if tensor.ndim == 4:
            # Batched: Check channel dimension at index 1
            if self.mean.shape[0] != tensor.shape[1] or self.std.shape[0] != tensor.shape[1]:
                raise ValueError(f"Mean/Std length ({self.mean.shape[0]}) must match tensor channels ({tensor.shape[1]}).")
            mean = self.mean[None, :, None, None].to(tensor.device)
            std = self.std[None, :, None, None].to(tensor.device)
        elif tensor.ndim == 3:
            # Unbatched: Check channel dimension at index 0
            if self.mean.shape[0] != tensor.shape[0] or self.std.shape[0] != tensor.shape[0]:
                raise ValueError(f"Mean/Std length ({self.mean.shape[0]}) must match tensor channels ({tensor.shape[0]}).")
            mean = self.mean[:, None, None].to(tensor.device)
            std = self.std[:, None, None].to(tensor.device)
        else:
            raise ValueError(f"Unsupported tensor dimension: {tensor.ndim}. Expected 3 or 4.")

        return torch.clamp(tensor * std + mean, 0, 1)

    def split_material(self, tensor):
        materials = torch.split(tensor, self.splits, dim=0)
        return materials

    def expand_material(self, materials, channels=3):
        h, w = materials[0].shape[-2:]

        return [mat.expand(channels, h, w) for mat in materials]

    def make_grid(self, tensor):
        materials = self.split_material(self.denormalize(tensor))
        materials = self.expand_material(materials)
        nrows = 1 if len(materials) <= 1 else 2
        #split returns a tuple but make grid expects a list
        # expand_material also converts to list
        return make_grid(materials, nrow=nrows)
