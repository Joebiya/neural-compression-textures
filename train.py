import os
import hydra
import datetime
from omegaconf import DictConfig, OmegaConf
from model.model import Model
from optimizer import get_optimizer_and_lr
from data.dataset import VariableTileDataset, sample_lod
import torch
import torch.nn.functional as F
import math
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils import get_lod_from_resolution, numel
from tqdm import tqdm
from torchvision.utils import make_grid
from torchvision.transforms.functional import to_pil_image


def compute_normal_cosine_loss(pred, target, normal_slice):
    """
    Compute cosine similarity loss for normal maps.
    
    Args:
        pred: Predicted tensor [B, C, H, W]
        target: Target tensor [B, C, H, W]
        normal_slice: Tuple (start, end) for normal map channels
    
    Returns:
        Cosine loss: 1 - mean(cosine_similarity)
    """
    start, end = normal_slice
    pred_normal = pred[:, start:end, :, :]
    target_normal = target[:, start:end, :, :]
    
    # Reshape to [B*H*W, C] for cosine similarity computation
    pred_flat = pred_normal.permute(0, 2, 3, 1).reshape(-1, end - start)
    target_flat = target_normal.permute(0, 2, 3, 1).reshape(-1, end - start)
    
    # Compute cosine similarity
    cosine_sim = F.cosine_similarity(pred_flat, target_flat, dim=1)
    
    # Return 1 - mean cosine similarity as loss
    return 1.0 - cosine_sim.mean()


@hydra.main(version_base=None, config_path="conf", config_name="base_config")
def train(config: DictConfig) -> None:
    device = torch.device(config.device)
    dtype = getattr(torch, config.dtype) if hasattr(torch, config.dtype) else torch.float32

    # Get normalization mode from config, default to 'fixed' for NTC alignment
    normalization_mode = config.dataset.get('normalization_mode', 'fixed')
    
    dataset = VariableTileDataset(
        config.dataset.image_path, 
        config.dataset.tile_size, 
        config.dataset.resolution, 
        dtype=dtype, 
        train_len=config.dataset.train_len,
        normalization_mode=normalization_mode
    )
    material = dataset.image
    dataloader = DataLoader(dataset, batch_size=config.dataloader.batch_size, shuffle=True, num_workers=config.dataloader.num_workers)
    texture_model = Model(config.model)
    # Following section is needed for inference
    # this tells the model how to split channels for different components
    # and how to denormalize
    texture_model.mean = material.mean
    texture_model.std = material.std
    texture_model.splits = material.get_material_splits()
    
    # Store normal map info for loss computation
    has_normal = material.has_normal_map()
    normal_slice = material.get_normal_slice() if has_normal else None
    normal_loss_weight = config.trainer.get('normal_loss_weight', 0.5)
    ####

    texture_model.to(device=device, dtype=dtype)
    print(f'number of elements {numel(texture_model)}')

    print("-" * 50)
    print(f"Training Start: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Epochs: {config.trainer.epochs}")
    print(f"Normalization Mode: {normalization_mode}")
    if has_normal:
        print(f"Normal Map Detected: Using cosine loss with weight {normal_loss_weight}")

    # Calculate Compression Stats
    # Original Size (Assuming 8-bit input per channel)
    # dataset.image.result_tensor is [C, H, W]
    original_size_bytes = dataset.image.result_tensor.numel() # 1 byte per element
    model_params = numel(texture_model)
    model_size_bytes = model_params # Assuming 8-bit quantization target (roughly 1 byte per param)
    
    compression_ratio = original_size_bytes / model_size_bytes
    bpp = (model_size_bytes * 8) / (dataset.image.result_tensor.shape[1] * dataset.image.result_tensor.shape[2])
    
    print(f"Original Data Size: {original_size_bytes / 1024 / 1024:.2f} MB")
    print(f"Model Size (Est. 8-bit): {model_size_bytes / 1024 / 1024:.2f} MB")
    print(f"Compression Ratio: {compression_ratio:.2f}x")
    print(f"Bits Per Pixel (bpp): {bpp:.2f}")
    print("-" * 50)

    optimizer, scheduler = get_optimizer_and_lr(texture_model, config.trainer.lr_features, config.trainer.lr_mlp, len(dataset), config.trainer.epochs, config.dataloader.batch_size)
    total_steps = config.trainer.epochs * (len(dataset) // config.dataloader.batch_size + (1 if len(dataset) % config.dataloader.batch_size else 0))
    
    # Progressive quantization training phases (NTC alignment)
    # Phase 1: Full precision (0% - quantize_start)
    # Phase 2: Quantization noise injection (quantize_start - quantize_freeze)
    # Phase 3: MLP fine-tuning with frozen grids (quantize_freeze - 100%)
    quantize_start = config.trainer.get('quantize_start', 0.7)
    quantize_freeze = config.trainer.get('quantize_freeze', 0.9)
    
    quantize_start_step = int(total_steps * quantize_start)
    quantize_freeze_step = int(total_steps * quantize_freeze)
    
    simulate_quantization = False  # Start with full precision
    grids_frozen = False
    current_phase = 1
    
    print(f"Training Phases:")
    print(f"  Phase 1 (Full Precision): Steps 0 - {quantize_start_step}")
    print(f"  Phase 2 (Quantization Noise): Steps {quantize_start_step} - {quantize_freeze_step}")
    print(f"  Phase 3 (MLP Fine-tuning): Steps {quantize_freeze_step} - {total_steps}")
    print("-" * 50)

    writer = SummaryWriter(log_dir=f"runs/{config.name}_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")

    lods = get_lod_from_resolution(config.dataset.resolution)
    global_step = 0
    
    for epoch in range(config.trainer.epochs):
        batch_progress = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch+1}/{config.trainer.epochs}", leave=True)
        for i, batch in batch_progress:
            # Check and update training phase
            if global_step >= quantize_start_step and current_phase == 1:
                current_phase = 2
                simulate_quantization = True
                print(f'\n[Step {global_step}] Entering Phase 2: Quantization Noise Injection')
            
            if global_step >= quantize_freeze_step and current_phase == 2:
                current_phase = 3
                print(f'\n[Step {global_step}] Entering Phase 3: MLP Fine-tuning')
                # Freeze feature grids
                texture_model.clamp_values()
                texture_model.quantize_grid_and_freeze()
                grids_frozen = True
                simulate_quantization = False  # No longer need to simulate
                print('Feature grids frozen and quantized')
            
            optimizer.zero_grad()

            lod = sample_lod(lods)
            pixel_values, coordinates = batch[lod]["pixel_values"], batch[lod]["coordinates"]
            tile_size = batch[lod]["tile_size"]
            pixel_values = pixel_values.to(device=device, dtype=dtype)
            coordinates = coordinates.to(device=device, dtype=torch.long)
            predictions = texture_model(coordinates, tile_size[0], tile_size[0], lod, quantize=simulate_quantization)
            
            # Compute MSE loss
            mse_loss = F.mse_loss(predictions, pixel_values)
            
            # Compute normal cosine loss if applicable
            if has_normal and normal_slice is not None:
                normal_cos_loss = compute_normal_cosine_loss(predictions, pixel_values, normal_slice)
                total_loss = mse_loss + normal_loss_weight * normal_cos_loss
            else:
                normal_cos_loss = torch.tensor(0.0)
                total_loss = mse_loss
            
            # Calculate PSNR on Denormalized (Real-world) Data
            with torch.no_grad():
                pred_denorm = texture_model.denormalize(predictions.detach())
                target_denorm = texture_model.denormalize(pixel_values.detach())
                
                mse_real = F.mse_loss(pred_denorm, target_denorm).item()
                psnr = -10.0 * math.log10(max(mse_real, 1e-10))
            
            total_loss.backward()

            postfix_dict = {"loss": total_loss.item(), "psnr": psnr, "phase": current_phase}
            if has_normal:
                postfix_dict["normal_loss"] = normal_cos_loss.item()
            batch_progress.set_postfix(postfix_dict)
            
            optimizer.step()
            scheduler.step()

            writer.add_scalar("Loss/total", total_loss.item(), global_step)
            writer.add_scalar("Loss/mse", mse_loss.item(), global_step)
            if has_normal:
                writer.add_scalar("Loss/normal_cosine", normal_cos_loss.item(), global_step)
            writer.add_scalar("Metrics/PSNR", psnr, global_step)
            writer.add_scalar("LR/features", optimizer.param_groups[0]['lr'], global_step)
            writer.add_scalar("LR/mlp", optimizer.param_groups[1]['lr'], global_step)
            writer.add_scalar("Training/phase", current_phase, global_step)

            if i % 10000 == 0:
                visualize(batch, texture_model, device, dtype, i, writer, global_step)

            # Clamp values during Phase 1 and 2
            if not grids_frozen:
                texture_model.clamp_values()
            
            global_step += 1
    
    # Final quantization if not already done
    if not grids_frozen:
        texture_model.clamp_values()
        texture_model.quantize_grid_and_freeze()
    
    visualize(batch, texture_model, device, dtype, -1, writer, global_step)
    writer.close()
    os.makedirs("saves", exist_ok=True)
    torch.save(texture_model.cpu(), f"saves/{config.name}.pt")


def visualize(batch, texture_model, device, dtype, idx, writer=None, global_step=None):
    with torch.no_grad():
        for lod in range(8):
            pixel_values, coordinates = batch[lod]["pixel_values"], batch[lod]["coordinates"]
            tile_size = batch[lod]["tile_size"]
            pixel_values = pixel_values.to(device=device, dtype=dtype)
            coordinates = coordinates.to(device=device, dtype=torch.long)
            predictions = texture_model(coordinates, tile_size[0], tile_size[0], lod)
            # predictions = predictions.cpu()
            materials = []
            for j in range(predictions.shape[0]):
                materials.append(texture_model.make_grid(predictions[j]).cpu())
            grid = make_grid(materials, nrow=4)
            os.makedirs("test_images", exist_ok=True)
            to_pil_image(grid).save(f"test_images/predictions_{idx+1}_{lod}.png")
            
            if writer and global_step is not None:
                writer.add_image(f"Prediction/LOD_{lod}", grid, global_step)



if __name__ == "__main__":
    train()
