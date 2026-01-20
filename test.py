import torch
import hydra
from omegaconf import DictConfig
from model.model import Model
from data.dataset import VariableTileDataset
from utils import calculate_psnr
import os
import datetime
from PIL import Image
import numpy as np

@hydra.main(version_base=None, config_path="conf", config_name="Asphalt021")
def main(config: DictConfig) -> None:
    device = torch.device(config.device)
    dtype = getattr(torch, config.dtype) if hasattr(torch, config.dtype) else torch.float32

    # Generate timestamp for output directory
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    print(f"Loading Ground Truth from: {config.dataset.image_path}")
    # Initialize dataset to get the ground truth image
    dataset = VariableTileDataset(config.dataset.image_path, config.dataset.tile_size, config.dataset.resolution, dtype=dtype, train_len=1)
    
    # Get the normalized ground truth tensor [C, H, W]
    
    gt_norm = dataset.image.result_tensor.to(device)
    # Denormalize to get values in [0, 1] range for valid PSNR calculation
    gt_denorm = dataset.image.denormalize(gt_norm)
    

    model_path = f"saves/{config.name}.pt"
    if not os.path.exists(model_path):
        # Try to find the best PSNR model first, then latest model with timestamp
        saves_dir = "saves"
        if os.path.exists(saves_dir):
            model_files = [f for f in os.listdir(saves_dir) if f.startswith(config.name) and f.endswith('.pt')]
            if model_files:
                # Prioritize best PSNR models
                best_models = [f for f in model_files if '_best_psnr' in f]
                if best_models:
                    # Sort by modification time and get the latest best model
                    best_models.sort(key=lambda x: os.path.getmtime(os.path.join(saves_dir, x)), reverse=True)
                    model_path = os.path.join(saves_dir, best_models[0])
                    print(f"Using best PSNR model: {model_path}")
                else:
                    # Fall back to latest model
                    model_files.sort(key=lambda x: os.path.getmtime(os.path.join(saves_dir, x)), reverse=True)
                    model_path = os.path.join(saves_dir, model_files[0])
                    print(f"Using latest model: {model_path}")
            else:
                print(f"\nError: Model checkpoint not found at {model_path}")
                print(f"Please train the model first using 'python train.py'")
                return
        else:
            print(f"\nError: Model checkpoint not found at {model_path}")
            print(f"Please train the model first using 'python train.py'")
            return

    print(f"Loading Model from: {model_path}")
    # Load the full model object
    # Note: weights_only=False is required to load the full model object (not just weights)
    model = torch.load(model_path, map_location=device, weights_only=False)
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
            print(f"--- Debugging Map: {name} ---")
            raw_slice = predictions_norm[start:end] # 归一化后的模型原始输出
            print(f"Norm range: {raw_slice.min().item():.4f} to {raw_slice.max().item():.4f}")

            denorm_slice = predictions_denorm[start:end] # 反归一化后的输出
            print(f"Denorm range: {denorm_slice.min().item():.4f} to {denorm_slice.max().item():.4f}")

            # 检查是否存在全为 1 的情况
            if torch.all(denorm_slice >= 1.0):
                print(f"Warning: {name} map is completely white before saving!")
    
            gt_slice = gt_denorm[start:end]
            pred_slice = predictions_denorm[start:end]
            
            map_psnr = calculate_psnr(gt_slice, pred_slice)
            print(f"  {name:<15}: {map_psnr:.4f} dB")
        print(f"{'='*40}")
        
        # -------------------------------------------------------------------
        # Save decompressed images
        # -------------------------------------------------------------------
        output_dir = f"outputs/{config.name}_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nSaving decompressed images to: {output_dir}/")
        
        # Move tensors to CPU and convert to numpy
        predictions_np = predictions_denorm.cpu().numpy()
        gt_np = gt_denorm.cpu().numpy()
        
        for name, (start, end) in material_slices.items():
            # Get the predicted and ground truth slices
            pred_slice = predictions_np[start:end]  # [C, H, W]
            gt_slice = gt_np[start:end]
            
            # Convert to [H, W, C] format and scale to [0, 255]
            pred_img = np.transpose(pred_slice, (1, 2, 0))  # [H, W, C]
            gt_img = np.transpose(gt_slice, (1, 2, 0))
            
            # Handle grayscale (1 channel) vs RGB (3 channels)
            if pred_img.shape[2] == 1:
                pred_img = pred_img.squeeze(2)  # [H, W]
                gt_img = gt_img.squeeze(2)
            
            # Convert to uint8
            pred_img = (pred_img * 255).clip(0, 255).astype(np.uint8)
            gt_img = (gt_img * 255).clip(0, 255).astype(np.uint8)
            
            # Save images
            Image.fromarray(pred_img).save(f"{output_dir}/{name}_decompressed.png")
            Image.fromarray(gt_img).save(f"{output_dir}/{name}_ground_truth.png")
            
            print(f"  Saved: {name}_decompressed.png & {name}_ground_truth.png")
        
        print(f"\n✓ All images saved successfully!")
        print(f"{'='*40}")

if __name__ == "__main__":
    main()
