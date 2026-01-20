import os
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_tensor, normalize
from torchvision.utils import make_grid


class Material:
    def __init__(self, normalization_mode='per_image'):
        """
        Initialize Material with specified normalization mode.
        
        Args:
            normalization_mode: One of 'per_image', 'fixed', 'dataset'
                - 'per_image': Calculate mean/std per image (original behavior)
                - 'fixed': Use fixed mean=0.5, std=0.5 (NTC default)
                - 'dataset': Use dataset-wide statistics (for multi-image training)
        """
        self.normalization_mode = normalization_mode
        self.keyword_order = ["diffuse", "normal", "roughness", "occlusion", "metallic", "specular", "displacement"]
        self.texture_keywords = {
            self.keyword_order[0]: ["diffuse", "albedo", "color", "diff"],
            self.keyword_order[1]: ["normal", "nor_gl"],
            self.keyword_order[2]: ["roughness", "rough"],
            self.keyword_order[3]: ["occlusion", "ao", "ambient"],
            self.keyword_order[4]: ["metallic", "metalness"],
            self.keyword_order[5]: ["specular"],
            self.keyword_order[6]: ["displacement", "disp"],
            # add other texture types and their possible keywords if needed
        }

        self.texture_configs = {
            self.keyword_order[0]: {"expected_channels": 3, "mode": "RGB"},
            self.keyword_order[1]: {"expected_channels": 3, "mode": "RGB"},
            self.keyword_order[2]: {"expected_channels": 1, "mode": "L"},
            self.keyword_order[3]: {"expected_channels": 1, "mode": "L"},
            self.keyword_order[4]: {"expected_channels": 1, "mode": "L"},
            self.keyword_order[5]: {"expected_channels": 1, "mode": "L"},
            self.keyword_order[6]: {"expected_channels": 1, "mode": "L"},
            # add other texture types if needed
        }

        self.result_tensor = None  # This will hold the final result
        self.material_slices = {}  # This will hold the material type to slice the result tensor by
        self.material_count = 0
        self.lod_cache = {}

    def get_lod_resolution(self, lod, resolution):
        if lod in self.lod_cache:
            return self.lod_cache[lod]
        else:
            self.lod_cache[lod] = torch.nn.functional.interpolate(self.result_tensor[None], size=(resolution, resolution), mode='bilinear', align_corners=True)[0]
            return self.lod_cache[lod]

    def identify_texture_type(self, filename):
        filename_lower = filename.lower()

        # Identify the texture type based on keywords in the filename
        for texture_type, keywords in self.texture_keywords.items():
            for keyword in keywords:
                if keyword in filename_lower:
                    return texture_type

        raise ValueError(f"Could not identify texture type from filename: {filename}")

    def process_images(self, directory, resolution, dtype=torch.float32):
        textures = {}
        # Loop through all files in the specified directory
        for filename in os.listdir(directory):
            if filename.endswith(('.png', '.jpg', '.jpeg', '.tiff')):  # add other file types if needed
                file_path = os.path.join(directory, filename)

                with Image.open(file_path) as img:
                    texture_type = self.identify_texture_type(filename)
                    if texture_type not in self.texture_configs:
                        raise ValueError(f"Unknown texture type: {texture_type}")

                    # Special handling for displacement maps
                    if texture_type == "displacement":
                        import numpy as np
                        
                        # Get raw pixel values before conversion
                        img_array = np.array(img)
                        
                        # Normalize based on dtype to [0, 1] float range
                        if img_array.dtype == np.uint16:
                            # Convert to float32 [0, 1] range, preserving full precision
                            img_array_float = img_array.astype(np.float32) / 65535.0
                        elif img_array.dtype == np.uint8:
                            img_array_float = img_array.astype(np.float32) / 255.0
                        else:
                            # Already float
                            img_array_float = img_array.astype(np.float32)
                        
                        # Convert to torch tensor and resize using torch interpolate
                        tensor = torch.from_numpy(img_array_float).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                        tensor = F.interpolate(tensor, size=(resolution, resolution), mode='bicubic', align_corners=False)
                        tensor = tensor.squeeze(0).to(dtype)  # [1, H, W]
                        
                    else:
                        # Standard processing for other texture types
                        img = img.convert(self.texture_configs[texture_type]['mode'])
                        img = img.resize((resolution, resolution), Image.BICUBIC)
                        tensor = to_tensor(img).to(dtype)

                    if tensor.shape[0] != self.texture_configs[texture_type]['expected_channels']:
                        raise ValueError(f"Expected {self.texture_configs[texture_type]['expected_channels']} channels, got {tensor.shape[0]}")

                    textures[texture_type] = tensor

        texture_list = []

        current_index = 0
        for texture_type in self.keyword_order:
            if texture_type in textures and textures[texture_type] is not None:
                texture_list.append(textures[texture_type])
                self.material_slices[texture_type] = (current_index, current_index + textures[texture_type].shape[0])
                current_index += textures[texture_type].shape[0]
                self.material_count += 1

        tensor = torch.cat(texture_list, dim=0)
        
        # Calculate mean and std based on normalization mode
        if self.normalization_mode == 'fixed':
            # NTC default: fixed normalization with mean=0.5, std=0.5
            # BUT: use per-channel statistics for displacement to preserve its range
            self.mean = torch.full((tensor.shape[0],), 0.5, dtype=dtype)
            self.std = torch.full((tensor.shape[0],), 0.5, dtype=dtype)
            
            # Override for displacement channel (if exists)
            if 'displacement' in self.material_slices:
                disp_start, disp_end = self.material_slices['displacement']
                disp_tensor = tensor[disp_start:disp_end]
                # Use actual min/max for displacement
                disp_mean = disp_tensor.mean(dim=[1, 2])
                disp_min = disp_tensor.amin(dim=[1, 2])
                disp_max = disp_tensor.amax(dim=[1, 2])
                disp_std = torch.max(disp_max - disp_mean, disp_mean - disp_min)
                # Avoid division by zero
                disp_std = torch.where(disp_std < 1e-6, torch.ones_like(disp_std), disp_std)
                
                self.mean[disp_start:disp_end] = disp_mean
                self.std[disp_start:disp_end] = disp_std
                
                # Show what normalized values will look like
                normalized_min = (disp_min - disp_mean) / disp_std
                normalized_max = (disp_max - disp_mean) / disp_std
                
        elif self.normalization_mode == 'dataset':
            # Dataset-wide statistics (placeholder for multi-image training)
            # For now, use per-image statistics
            self.mean = tensor.mean(dim=[1, 2])
            min_val = tensor.amin(dim=[1, 2])
            max_val = tensor.amax(dim=[1, 2])
            self.std = torch.max(max_val - self.mean, self.mean - min_val)
        else:  # 'per_image' (default, original behavior)
            self.mean = tensor.mean(dim=[1, 2])
            min_val = tensor.amin(dim=[1, 2])
            max_val = tensor.amax(dim=[1, 2])
            self.std = torch.max(max_val - self.mean, self.mean - min_val)
        
        self.result_tensor = self.normalize(tensor)

    def slice_by_material(self, material_type):
        if material_type in self.material_slices:
            start, end = self.material_slices[material_type]
            return self.result_tensor[start:end]
        else:
            raise ValueError(f"Material type '{material_type}' not found in processed tensor.")
    
    def has_normal_map(self):
        """Check if this material contains a normal map."""
        return 'normal' in self.material_slices
    
    def get_normal_slice(self):
        """Get the channel indices for normal map."""
        if 'normal' in self.material_slices:
            return self.material_slices['normal']
        return None

    def normalize(self, tensor=None):
        if tensor is None:
            tensor = self.result_tensor
        # This method assumes the input mean and std are tensors with the same number of elements as channels in 'tensor'
        if self.mean.shape[0] != tensor.shape[0] or self.std.shape[0] != tensor.shape[0]:
            raise ValueError("Mean and std length must be equal to the number of channels in the tensor.")

        # Ensure mean and std are on the same device as the input tensor
        mean = self.mean.to(tensor.device)
        std = self.std.to(tensor.device)
        tensor = normalize(tensor, mean, std)
        return tensor

    def denormalize(self, tensor=None):
        """
        Denormalize tensor back to original range.
        
        Note: We do NOT clamp to [0,1] here because displacement maps
        may have values outside this range. Clamping should be done
        only when saving to 8-bit formats (PNG/JPEG).
        """
        if tensor is None:
            tensor = self.result_tensor
        # This method assumes the input mean and std are tensors with the same number of elements as channels in 'tensor'
        if self.mean.shape[0] != tensor.shape[0] or self.std.shape[0] != tensor.shape[0]:
            raise ValueError("Mean and std length must be equal to the number of channels in the tensor.")

        # Ensure mean and std are on the same device as the input tensor
        mean = self.mean.to(tensor.device)
        std = self.std.to(tensor.device)
        return tensor * std[:, None, None] + mean[:, None, None]

    def get_material_splits(self):
        return [self.material_slices[t][1]-self.material_slices[t][0] for t in self.keyword_order if t in self.material_slices]

    def split_material(self, tensor=None):
        if tensor is None:
            tensor = self.result_tensor
        materials = torch.split(tensor, self.get_material_splits(), dim=0)
        return materials

    def expand_material(self, materials, channels=3):
        h, w = materials[0].shape[-2:]

        return [mat.expand(channels, h, w) for mat in materials]

    def make_grid(self, tensor=None):
        if tensor is None:
            tensor = self.result_tensor
        materials = self.split_material(self.denormalize(tensor))
        materials = self.expand_material(materials)
        nrows = 1 if len(materials) <= 1 else 2
        #split returns a tuple but make grid expects a list
        # expand_material also converts to list
        return make_grid(materials, nrow=nrows)
