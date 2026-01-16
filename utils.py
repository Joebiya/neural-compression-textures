import math
import torch


def get_lod_from_resolution(resolution):
    return list(range(int(math.log2(resolution))+1))


def numel(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_psnr(img1, img2):
    """
    Calculate PSNR between two tensors.
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))