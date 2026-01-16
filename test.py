import torch
import hydra
from omegaconf import DictConfig
from model.model import Model
from data.dataset import VariableTileDataset
from utils import calculate_psnr
import os

@hydra.main(version_base=None, config_path="conf", config_name="base_config")
def main(config: DictConfig) -> None:
    device = torch.device(config.device)
    dtype = getattr(torch, config.dtype) if hasattr(torch, config.dtype) else torch.float32

    print(f"Loading Ground Truth from: {config.dataset.image_path}")
    # Initialize dataset to get the ground truth image
    dataset = VariableTileDataset(config.dataset.image_path, config.dataset.tile_size, config.dataset.resolution, dtype=dtype, train_len=1)
    
    # Get the normalized ground truth tensor [C, H, W]
    gt_norm = dataset.image.result_tensor.to(device)
    # Denormalize to get values in [0, 1] range for valid PSNR calculation
    gt_denorm = dataset.image.denormalize(gt_norm)

    model_path = f"saves/{config.name}.pt"
    if not os.path.exists(model_path):
        print(f"\nError: Model checkpoint not found at {model_path}")
        print(f"Please train the model first using 'python train.py'")
        return

    print(f"Loading Model from: {model_path}")
    # Load the full model object
    model = torch.load(model_path, map_location=device)
    model.eval()
    model.to(device=device, dtype=dtype)

    # Ensure model has the correct split information
    if model.splits is None:
        model.splits = dataset.image.get_material_splits()

    print("Running Inference/Decompression...")
    with torch.no_grad():
        # Prepare coordinates for the full image (LOD 0)
        h, w = config.dataset.resolution, config.dataset.resolution
        # Coordinate (0, 0) for the top-left corner
        coordinates = torch.tensor([[0, 0]], device=device, dtype=torch.long)
        
        # Forward pass to get normalized predictions
        # Note: we pass lod=0 for full resolution
        predictions_norm = model(coordinates, h, w, lod=0, quantize=False)
        predictions_norm = predictions_norm.squeeze(0) # Remove batch dim -> [C, H, W]

        # Denormalize predictions
        predictions_denorm = model.denormalize(predictions_norm)

        # -------------------------------------------------------------------
        # Calculate PSNR
        # -------------------------------------------------------------------
        total_psnr = calculate_psnr(gt_denorm, predictions_denorm)
        
        print(f"\n{'='*40}")
        print(f"Evaluation Results (Resolution: {h}x{w})")
        print(f"{'='*40}")
        print(f"Overall PSNR: {total_psnr:.4f} dB")
        print(f"{'-'*40}")
        
        # Calculate Per-Map PSNR
        print("Per-Material Map PSNR:")
        material_slices = dataset.image.material_slices
        
        for name, (start, end) in material_slices.items():
            gt_slice = gt_denorm[start:end]
            pred_slice = predictions_denorm[start:end]
            
            map_psnr = calculate_psnr(gt_slice, pred_slice)
            print(f"  {name:<15}: {map_psnr:.4f} dB")
        print(f"{'='*40}")

if __name__ == "__main__":
    main()
