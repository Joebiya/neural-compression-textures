# Random Access Neural Compression of Material Textures

## Project Overview

This project is an unofficial PyTorch implementation of the paper **"Random Access Neural Compression of Material Textures"**. It aims to compress material textures (including multiple maps like Albedo, Normal, Roughness, etc.) by overfitting a neural network to the specific texture data.

The architecture consists of:
-   **Feature Grids:** Multi-resolution grid-based learnable features.
-   **MLP:** A small Multi-Layer Perceptron that maps interpolated features to pixel values.
-   **Quantization:** Support for quantizing the learned features for compression.

The system allows for random access to texture data at various Levels of Detail (LoD).

## Prerequisites

The project relies on Python and the following key libraries:
-   `torch` (PyTorch)
-   `torchvision`
-   `hydra-core` (Configuration)
-   `omegaconf`
-   `tqdm` (Progress bars)
-   `numpy`
-   `Pillow` (PIL)

## Configuration

Configuration is managed using **Hydra**. The main configuration file is located at `conf/base_config.yaml`.

Key configuration parameters include:
-   `dataset`: Path to input images (`image_path`), tile size, and resolution.
-   `model`: Architecture details (channels, layers, feature grid specs).
-   `trainer`: Learning rates and epochs.
-   `dataloader`: Batch size and workers.

## Usage

### Training

To start training on the default texture set defined in `conf/base_config.yaml`:

```bash
python train.py
```

You can override configuration parameters from the command line using Hydra syntax. For example, to change the batch size or epochs:

```bash
python train.py dataloader.batch_size=16 trainer.epochs=10
```

### Outputs

-   **Checkpoints:** Trained models are saved to the `saves/` directory (e.g., `saves/ground068_model_quantcheck.pt`).
-   **Visualizations:** During training, visualization images of the predictions are saved to the `test_images/` directory.

## Directory Structure

-   `conf/`: Hydra configuration files.
-   `data/`: Dataset loading and material processing logic.
    -   `dataset.py`: `VariableTileDataset` implementation handling LoDs and tiling.
    -   `material.py`: Logic for reading and processing texture map images.
-   `model/`: Neural network architecture.
    -   `model.py`: Main `Model` class combining Features and MLP.
    -   `feature.py` & `grid.py`: Implementation of the multi-resolution feature grids.
    -   `mlp.py`: The decoding MLP.
-   `texture_sets/`: Directory containing input texture images.
-   `train.py`: Main training script.
-   `optimizer.py`: Optimizer and scheduler setup.
-   `utils.py`: Utility functions.

## Development Conventions

-   **Configuration:** Always prefer modifying or extending the Hydra configuration over hardcoding values in scripts.
-   **Data Loading:** The `VariableTileDataset` handles the complexity of sampling specific Levels of Detail (LoD) and tiles. Ensure any data pipeline changes respect this structure.
-   **Model Architecture:** The model is split into `Features` (the grid) and `MLP` (the decoder). This separation is crucial for the quantization and compression scheme.
