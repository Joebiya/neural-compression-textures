"""
Batch Training Script for Neural Compression Textures

This script automatically processes multiple materials in a directory,
generates configuration files, and trains models for each material.
"""

import os
import sys
import argparse
import logging
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import subprocess

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.config_generator import (
    detect_material_properties,
    generate_config_file,
    setup_logging
)
from utils import numel

logger = logging.getLogger(__name__)


class TrainingResult:
    """Container for training results"""
    def __init__(self, material_name: str):
        self.material_name = material_name
        self.status = "pending"  # pending, success, failed, skipped
        self.start_time = None
        self.end_time = None
        self.duration = 0.0
        self.error_message = None
        self.config_path = None
        self.psnr = None
    
    def mark_started(self):
        self.start_time = time.time()
        self.status = "running"
    
    def mark_success(self, psnr=None):
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time
        self.status = "success"
        self.psnr = psnr
    
    def mark_failed(self, error_message: str):
        self.end_time = time.time()
        if self.start_time:
            self.duration = self.end_time - self.start_time
        self.status = "failed"
        self.error_message = error_message
    
    def mark_skipped(self, reason: str):
        self.status = "skipped"
        self.error_message = reason


def scan_material_directories(root_dir: str) -> List[Path]:
    """
    Scan root directory for material subdirectories.
    
    Args:
        root_dir: Root directory containing material folders
        
    Returns:
        List of Path objects for each material directory
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        raise ValueError(f"Root directory does not exist: {root_dir}")
    
    material_dirs = []
    image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.tif'}
    
    # Scan for subdirectories containing image files
    for item in root_path.iterdir():
        if item.is_dir():
            # Check if directory contains texture files
            has_textures = any(
                f.suffix.lower() in image_extensions 
                for f in item.iterdir() 
                if f.is_file()
            )
            if has_textures:
                material_dirs.append(item)
                logger.info(f"Found material directory: {item.name}")
    
    logger.info(f"Total material directories found: {len(material_dirs)}")
    return sorted(material_dirs)


def process_material(
    material_dir: Path,
    conf_dir: str,
    force_update: bool,
    skip_existing: bool,
    dry_run: bool,
    verbose: bool
) -> TrainingResult:
    """
    Process a single material: detect properties, generate config, and train.
    
    Args:
        material_dir: Path to material directory
        conf_dir: Configuration directory
        force_update: Force update existing configs
        skip_existing: Skip materials with existing configs
        dry_run: Don't actually train, just generate configs
        verbose: Verbose logging
        
    Returns:
        TrainingResult object
    """
    material_name = material_dir.name
    result = TrainingResult(material_name)
    
    try:
        # Check if config already exists
        config_file = Path(conf_dir) / f"{material_name}.yaml"
        result.config_path = str(config_file)
        
        if config_file.exists() and skip_existing and not force_update:
            logger.info(f"Skipping {material_name}: config already exists")
            result.mark_skipped("Config already exists")
            return result
        
        # Detect material properties
        logger.info(f"Detecting properties for {material_name}...")
        detected_props = detect_material_properties(str(material_dir))
        
        logger.info(
            f"  Resolution: {detected_props['resolution']}, "
            f"Channels: {detected_props['out_channels']}, "
            f"Textures: {', '.join(detected_props['texture_types'])}"
        )
        
        # Generate configuration file
        logger.info(f"Generating config for {material_name}...")
        config = generate_config_file(
            material_name=material_name,
            material_dir=str(material_dir.absolute()),
            detected_props=detected_props,
            conf_dir=conf_dir,
            force_update=force_update,
            dry_run=dry_run
        )
        
        if verbose:
            logger.debug(f"Generated config:\n{config}")
        
        # Train model (unless dry_run)
        if not dry_run:
            # Calculate and display compression statistics before training
            try:
                resolution = detected_props['resolution']
                out_channels = detected_props['out_channels']
                
                # Calculate original data size (assuming 8-bit per channel)
                original_size_bytes = resolution * resolution * out_channels
                
                # Estimate model size based on base_config.yaml settings
                # Regular grids (aligned with MetalPlates013 structure):
                # Level 0: 512x512x6, Level 1: 128x128x6, Level 2: 32x32x6, Level 3: 8x8x6
                # Note: These will be scaled based on material resolution
                scale_factor = resolution / 1024  # Assuming base is 1024
                grid_params = (
                    int((512 * scale_factor) * (512 * scale_factor) * 6) +  # Level 0
                    int((128 * scale_factor) * (128 * scale_factor) * 6) +  # Level 1
                    int((32 * scale_factor) * (32 * scale_factor) * 6) +    # Level 2
                    int((8 * scale_factor) * (8 * scale_factor) * 6)        # Level 3
                )
                
                # MLP parameters: in_channels=7, hidden=24, layers=2, out_channels
                # Input layer: 7 * 24 + 24 (bias) = 192
                # Hidden layer: 24 * 24 + 24 = 600
                # Output layer: 24 * out_channels + out_channels
                mlp_params = (7 * 24 + 24) + (24 * 24 + 24) + (24 * out_channels + out_channels)
                
                model_params = grid_params + mlp_params
                model_size_bytes = model_params  # Assuming 8-bit quantization (1 byte per param)
                
                compression_ratio = original_size_bytes / model_size_bytes
                bpp = (model_size_bytes * 8) / (resolution * resolution)
                
                logger.info("")
                logger.info("=" * 50)
                logger.info("COMPRESSION STATISTICS (Estimated)")
                logger.info("=" * 50)
                logger.info(f"Resolution: {resolution}x{resolution}")
                logger.info(f"Output Channels: {out_channels}")
                logger.info(f"Original Data Size: {original_size_bytes / 1024 / 1024:.2f} MB")
                logger.info(f"Model Size (Est. 8-bit): {model_size_bytes / 1024 / 1024:.2f} MB")
                logger.info(f"Model Parameters: {model_params:,}")
                logger.info(f"  - Feature Grids: {grid_params:,}")
                logger.info(f"  - MLP Network: {mlp_params:,}")
                logger.info(f"Compression Ratio: {compression_ratio:.2f}x")
                logger.info(f"Bits Per Pixel (bpp): {bpp:.2f}")
                logger.info("=" * 50)
                logger.info("")
            except Exception as e:
                logger.warning(f"Could not calculate compression stats: {e}")
            
            logger.info(f"Starting training for {material_name}...")
            result.mark_started()
            
            # Run training using Hydra
            cmd = [
                sys.executable,
                "train.py",
                f"--config-name={material_name}"
            ]
            
            logger.debug(f"Running command: {' '.join(cmd)}")
            
            # Run with real-time output
            process = subprocess.Popen(
                cmd,
                cwd=str(project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            # Capture output in real-time
            output_lines = []
            for line in process.stdout:
                output_lines.append(line)
                # Print training progress (epochs and batch progress)
                if any(keyword in line for keyword in ['Epoch', 'it/s', 'PSNR', 'Evaluation']):
                    print(line.rstrip())
            
            process.wait()
            
            if process.returncode == 0:
                logger.info(f"Training completed successfully for {material_name}")
                result.mark_success()
            else:
                error_msg = f"Training failed with return code {process.returncode}"
                # Get last 500 chars of output
                full_output = ''.join(output_lines)
                if full_output:
                    error_msg += f"\n{full_output[-500:]}"
                logger.error(f"Training failed for {material_name}: {error_msg}")
                result.mark_failed(error_msg)
        else:
            logger.info(f"Dry-run mode: skipping training for {material_name}")
            result.mark_skipped("Dry-run mode")
        
    except Exception as e:
        error_msg = f"Error processing {material_name}: {str(e)}"
        logger.error(error_msg, exc_info=verbose)
        result.mark_failed(error_msg)
    
    return result


def generate_report(results: List[TrainingResult], output_file: str = None):
    """
    Generate and display training summary report.
    
    Args:
        results: List of TrainingResult objects
        output_file: Optional file path to save report
    """
    total = len(results)
    success = sum(1 for r in results if r.status == "success")
    failed = sum(1 for r in results if r.status == "failed")
    skipped = sum(1 for r in results if r.status == "skipped")
    
    total_time = sum(r.duration for r in results if r.duration > 0)
    avg_time = total_time / success if success > 0 else 0
    
    # Build report
    report_lines = [
        "=" * 80,
        "BATCH TRAINING SUMMARY REPORT",
        "=" * 80,
        f"Total materials: {total}",
        f"Successful: {success}",
        f"Failed: {failed}",
        f"Skipped: {skipped}",
        f"Total training time: {total_time:.2f}s ({total_time/60:.2f}m)",
        f"Average time per material: {avg_time:.2f}s",
        "",
        "DETAILED RESULTS:",
        "-" * 80,
    ]
    
    for result in results:
        status_symbol = {
            "success": "[+]",
            "failed": "[X]",
            "skipped": "[O]",
            "pending": "[?]",
            "running": "[-]"
        }.get(result.status, "[?]")
        
        line = f"{status_symbol} {result.material_name:<30} {result.status:<10}"
        
        if result.duration > 0:
            line += f" {result.duration:>8.2f}s"
        
        if result.psnr:
            line += f" PSNR: {result.psnr:.2f}"
        
        if result.error_message and result.status == "failed":
            line += f"\n  Error: {result.error_message[:100]}"
        
        report_lines.append(line)
    
    report_lines.extend([
        "-" * 80,
        f"Report generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 80
    ])
    
    report = "\n".join(report_lines)
    
    # Print to console
    print("\n" + report)


def main():
    parser = argparse.ArgumentParser(
        description="Batch training script for neural compression textures"
    )
    
    parser.add_argument(
        "--root_dir",
        type=str,
        default="dataset",
        help="Root directory containing material subdirectories (default: dataset)"
    )
    
    parser.add_argument(
        "--conf_dir",
        type=str,
        default="conf",
        help="Directory for configuration files (default: conf)"
    )
    
    parser.add_argument(
        "--force_update",
        action="store_true",
        help="Force update existing configuration files"
    )
    
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip materials that already have configuration files"
    )
    
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Generate configs only, don't train models"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging (DEBUG level)"
    )
    
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="Save summary report to file (default: batch_train_report_<timestamp>.txt)"
    )
    
    parser.add_argument(
        "--materials",
        type=str,
        nargs="+",
        default=None,
        help="Process only specific materials (by name)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(verbose=args.verbose)
    
    logger.info("=" * 80)
    logger.info("BATCH TRAINING STARTED")
    logger.info("=" * 80)
    logger.info(f"Root directory: {args.root_dir}")
    logger.info(f"Config directory: {args.conf_dir}")
    logger.info(f"Force update: {args.force_update}")
    logger.info(f"Skip existing: {args.skip_existing}")
    logger.info(f"Dry run: {args.dry_run}")
    logger.info("=" * 80)
    
    try:
        # Scan for material directories
        material_dirs = scan_material_directories(args.root_dir)
        
        if not material_dirs:
            logger.error(f"No material directories found in {args.root_dir}")
            return 1
        
        # Filter by specific materials if requested
        if args.materials:
            material_dirs = [
                d for d in material_dirs 
                if d.name in args.materials
            ]
            logger.info(f"Filtered to {len(material_dirs)} specified materials")
        
        # Process each material
        results = []
        for i, material_dir in enumerate(material_dirs, 1):
            logger.info("")
            logger.info(f"[{i}/{len(material_dirs)}] Processing: {material_dir.name}")
            logger.info("-" * 80)
            
            result = process_material(
                material_dir=material_dir,
                conf_dir=args.conf_dir,
                force_update=args.force_update,
                skip_existing=args.skip_existing,
                dry_run=args.dry_run,
                verbose=args.verbose
            )
            
            results.append(result)
            logger.info(f"Status: {result.status}")
        
        # Generate report (console only, no file output)
        generate_report(results, output_file=None)
        
        # Return exit code based on results
        failed_count = sum(1 for r in results if r.status == "failed")
        return 1 if failed_count > 0 else 0
        
    except Exception as e:
        logger.error(f"Batch training failed: {e}", exc_info=args.verbose)
        return 1


if __name__ == "__main__":
    sys.exit(main())
