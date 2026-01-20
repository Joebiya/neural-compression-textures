"""
Configuration Generator for Neural Compression Textures

This module provides utilities to automatically detect material properties
(resolution, channels) from texture files and generate/update configuration files.
"""

import os
import logging
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from PIL import Image
import yaml

# Setup logging
logger = logging.getLogger(__name__)


def validate_resolution(resolution: int) -> int:
    """
    Validate and adjust resolution to be a power of 2.
    
    Args:
        resolution: Input resolution value
        
    Returns:
        Adjusted resolution as power of 2
        
    Raises:
        ValueError: If resolution is invalid
    """
    if resolution <= 0:
        raise ValueError(f"Resolution must be positive, got {resolution}")
    
    # Check if already power of 2
    if resolution & (resolution - 1) == 0:
        return resolution
    
    # Find nearest power of 2
    power = math.ceil(math.log2(resolution))
    adjusted = 2 ** power
    
    logger.warning(f"Resolution {resolution} is not a power of 2, adjusting to {adjusted}")
    return adjusted


def calculate_out_channels(texture_types: List[str], texture_configs: Dict) -> int:
    """
    Calculate total output channels based on detected texture types.
    
    Args:
        texture_types: List of detected texture type names
        texture_configs: Dictionary mapping texture types to their configurations
        
    Returns:
        Total number of output channels
    """
    total_channels = 0
    for texture_type in texture_types:
        if texture_type in texture_configs:
            total_channels += texture_configs[texture_type]['expected_channels']
        else:
            logger.warning(f"Unknown texture type: {texture_type}, skipping")
    
    logger.info(f"Calculated total channels: {total_channels} from textures: {texture_types}")
    return total_channels


def detect_material_properties(material_dir: str) -> Dict:
    """
    Detect material properties by scanning texture files in a directory.
    
    Args:
        material_dir: Path to directory containing texture files
        
    Returns:
        Dictionary containing:
            - resolution: Detected texture resolution (power of 2)
            - out_channels: Total number of output channels
            - texture_types: List of detected texture types
            - material_name: Name of the material (directory name)
            
    Raises:
        ValueError: If no valid texture files found or detection fails
    """
    material_path = Path(material_dir)
    if not material_path.exists():
        raise ValueError(f"Material directory does not exist: {material_dir}")
    
    if not material_path.is_dir():
        raise ValueError(f"Path is not a directory: {material_dir}")
    
    # Import Material class to use its texture identification logic
    from data.material import Material
    material = Material()
    
    # Scan for image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.tif'}
    texture_files = []
    
    for file in material_path.iterdir():
        if file.suffix.lower() in image_extensions:
            texture_files.append(file)
    
    if not texture_files:
        raise ValueError(f"No texture files found in {material_dir}")
    
    logger.info(f"Found {len(texture_files)} texture files in {material_dir}")
    
    # Detect resolution from first valid image
    resolution = None
    for texture_file in texture_files:
        try:
            with Image.open(texture_file) as img:
                width, height = img.size
                
                # Handle non-square textures
                if width != height:
                    logger.warning(
                        f"Non-square texture detected: {texture_file.name} ({width}x{height}), "
                        f"using larger dimension"
                    )
                    resolution = max(width, height)
                else:
                    resolution = width
                
                # Validate and adjust resolution
                resolution = validate_resolution(resolution)
                logger.info(f"Detected resolution: {resolution} from {texture_file.name}")
                break
                
        except Exception as e:
            logger.warning(f"Failed to read {texture_file.name}: {e}")
            continue
    
    if resolution is None:
        raise ValueError(f"Could not detect resolution from any texture file in {material_dir}")
    
    # Identify texture types
    texture_types = []
    for texture_file in texture_files:
        try:
            texture_type = material.identify_texture_type(texture_file.name)
            if texture_type not in texture_types:
                texture_types.append(texture_type)
                logger.info(f"Identified {texture_file.name} as {texture_type}")
        except ValueError as e:
            logger.warning(f"Could not identify texture type for {texture_file.name}: {e}")
            continue
    
    if not texture_types:
        raise ValueError(f"Could not identify any texture types in {material_dir}")
    
    # Sort texture types by keyword order for consistency
    texture_types_sorted = [t for t in material.keyword_order if t in texture_types]
    
    # Calculate total output channels
    out_channels = calculate_out_channels(texture_types_sorted, material.texture_configs)
    
    material_name = material_path.name
    
    result = {
        'resolution': resolution,
        'out_channels': out_channels,
        'texture_types': texture_types_sorted,
        'material_name': material_name,
        'material_dir': str(material_path.absolute())
    }
    
    logger.info(f"Material properties detected: {result}")
    return result


def generate_config_file(
    material_name: str,
    material_dir: str,
    detected_props: Dict,
    conf_dir: str = "conf",
    template_path: Optional[str] = None,
    force_update: bool = False,
    dry_run: bool = False
) -> Dict:
    """
    Generate or update a configuration file for a material.
    
    Args:
        material_name: Name of the material
        material_dir: Path to material texture directory
        detected_props: Dictionary with detected properties (resolution, out_channels, etc.)
        conf_dir: Directory where config files are stored
        template_path: Optional path to template config file
        force_update: If True, update existing config files
        dry_run: If True, return config without writing to file
        
    Returns:
        Dictionary containing the generated configuration
        
    Raises:
        ValueError: If configuration generation fails
    """
    conf_path = Path(conf_dir)
    config_file = conf_path / f"{material_name}.yaml"
    
    # Check if base_config.yaml exists
    base_config_path = conf_path / "base_config.yaml"
    if not base_config_path.exists():
        raise ValueError(
            f"base_config.yaml not found in {conf_dir}. "
            "Please ensure base_config.yaml exists with complete model configuration."
        )
    
    # Check if config already exists
    if config_file.exists() and not force_update:
        logger.info(f"Config file already exists: {config_file}, skipping (use --force_update to override)")
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)
    
    # Load template or use hardcoded minimal template
    if template_path and Path(template_path).exists():
        logger.info(f"Using template: {template_path}")
        with open(template_path, 'r') as f:
            config = yaml.safe_load(f) or {}
    elif (conf_path / "template_config.yaml").exists():
        logger.info("Using default template: template_config.yaml")
        with open(conf_path / "template_config.yaml", 'r') as f:
            config = yaml.safe_load(f) or {}
    else:
        # Use hardcoded minimal template that inherits from base_config
        logger.info("Using hardcoded minimal template (template_config.yaml not found)")
        config = {
            'defaults': ['base_config', '_self_'],
            'name': 'PLACEHOLDER',
            'dataset': {
                'image_path': 'PLACEHOLDER',
                'resolution': 1024,
                'tile_size': 256,
                'train_len': 100000,
                'normalization_mode': 'fixed'
            },
            'model': {
                'out_channels': 8
            }
        }
    
    # Ensure config has required structure
    if 'defaults' not in config:
        config['defaults'] = ['base_config', '_self_']
    
    # Set material-specific fields (only dataset and out_channels)
    config['name'] = material_name
    
    # Initialize nested dictionaries if they don't exist
    if 'dataset' not in config:
        config['dataset'] = {}
    if 'model' not in config:
        config['model'] = {}
    
    # Set detected properties (only dataset-specific and out_channels)
    config['dataset']['image_path'] = material_dir
    config['dataset']['resolution'] = detected_props['resolution']
    config['model']['out_channels'] = detected_props['out_channels']
    
    # Remove fields that should be inherited from base_config
    # These should not be in material-specific configs
    fields_to_remove = [
        ('model', 'hidden_channels'),
        ('model', 'num_layers'),
        ('model', 'in_channels'),
        ('model', 'features'),
        ('trainer',),
        ('dataloader',),
        ('feature_levels',)
    ]
    
    for field_path in fields_to_remove:
        if len(field_path) == 1:
            # Top-level field
            if field_path[0] in config:
                del config[field_path[0]]
        elif len(field_path) == 2:
            # Nested field
            if field_path[0] in config and field_path[1] in config[field_path[0]]:
                del config[field_path[0]][field_path[1]]
    
    logger.info(f"Generated config for {material_name}: resolution={detected_props['resolution']}, "
                f"out_channels={detected_props['out_channels']}")
    
    # Write config file unless dry_run
    if not dry_run:
        conf_path.mkdir(parents=True, exist_ok=True)
        with open(config_file, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        logger.info(f"Config file written to: {config_file}")
    else:
        logger.info("Dry-run mode: config not written to file")
    
    return config


def setup_logging(verbose: bool = False):
    """
    Setup logging configuration.
    
    Args:
        verbose: If True, set log level to DEBUG, otherwise INFO
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
