# Random Access Neural Compression of Material Textures (材质纹理的随机访问神经压缩)

这是论文 **"Random Access Neural Compression of Material Textures"** 的非官方 PyTorch 实现。
[项目主页](https://research.nvidia.com/labs/rtr/neural_texture_compression/)

本项目旨在将高质量的材质纹理压缩到神经网络中，允许随机访问和多分辨率查询。它通过将一个小型的 MLP 和一个多分辨率特征网格过拟合到特定的纹理集（如反照率、法线、粗糙度等）来实现这一目标。

## 开发状态

- [x] 单图训练
- [x] 纹理集训练（反照率、法线、粗糙度等）
- [x] 量化训练
- [x] 推理脚本
- [ ] 示例

## 环境要求

安装依赖项：

```bash
pip install torch torchvision hydra-core omegaconf tqdm pillow numpy
```

## 如何训练

要在一个纹理集上训练模型，请使用 `train.py`。训练配置由 Hydra 管理。

### 1. 准备数据

将你的纹理图片放入 `texture_sets` 目录下。每种材质都应该有自己的文件夹。

**目录结构：**
```
texture_sets/
└── YourMaterialName/
    ├── YourMaterialName_Color.jpg      (漫反射/反照率必须)
    ├── YourMaterialName_NormalGL.jpg   (法线必须)
    ├── YourMaterialName_Roughness.jpg  (可选)
    ├── YourMaterialName_AmbientOcclusion.jpg (可选)
    └── ...
```

**命名约定：**
脚本会根据文件名自动检测贴图类型。请确保文件名包含以下关键词（不区分大小写）：
-   **Color/Albedo (颜色/反照率):** `diffuse`, `albedo`, `color`, `diff`
-   **Normal (法线):** `normal`, `nor_gl`
-   **Roughness (粗糙度):** `roughness`, `rough`
-   **Ambient Occlusion (环境光遮蔽):** `occlusion`, `ao`, `ambient`
-   **Metallic (金属度):** `metallic`, `metalness`
-   **Specular (高光):** `specular`
-   **Displacement (置换):** `displacement`, `disp`

### 2. 运行训练

使用默认配置（默认指向 `texture_sets/Ground068_1K-JPG`）进行训练：

```bash
python train.py
```

### 3. 自定义训练

你可以通过命令行覆盖任何配置参数。

**在自定义数据集上训练：**
```bash
python train.py dataset.image_path="texture_sets/YourMaterialName" name="my_custom_model"
```

**调整训练参数：**
```bash
# 修改 batch size 和 epochs
python train.py dataloader.batch_size=16 trainer.epochs=10

# 修改分辨率 (默认为 1024)
python train.py dataset.resolution=2048
```

### 4. 批量训练 (Batch Training)

如果你有多个纹理集需要压缩，可以使用 `batch_train.py` 脚本自动处理整个目录。

**准备工作：**
确保你的纹理文件夹都放在同一个根目录下，例如：
```
MyTextures/
├───Wood01/
├───Stone02/
└───Metal03/
```

**运行命令：**

```bash
# 批量训练 MyTextures 目录下的所有纹理
python batch_train.py --root_dir "MyTextures"

# 你也可以指定 epoch 数量（例如快速测试）
python batch_train.py --root_dir "MyTextures" --epochs 500
```

脚本会自动为每个子文件夹运行训练，并将生成的模型保存到 `saves/` 目录下，命名格式为 `文件夹名_compressed.pt`。

## 如何测试 (评估)

训练完成后，你可以使用 `test.py` 来评估模型的重建质量。脚本会计算解压后图像与原始图像之间的峰值信噪比 (PSNR)。

**运行测试：**

```bash
# 使用默认模型 (saves/ground068_model_quantcheck.pt)
python test.py

# 指定你的自定义模型名称
python test.py name="my_custom_model"

# 指定对应的数据集路径 (如果不是默认的)
python test.py name="my_custom_model" dataset.image_path="texture_sets/YourMaterialName"
```

脚本将会输出整体图像的 PSNR 以及每个独立通道（如 Diffuse, Normal）的 PSNR 值。

## 输出

-   **压缩后的文件 (模型):** 
    -   保存位置: `saves/` 目录。
    -   文件名: 例如 `saves/ground068_model_quantcheck.pt` (取决于你的配置名称)。
    -   **注意:** 这个 `.pt` 文件 **就是** 压缩后的纹理数据。它包含了神经网络的权重和压缩后的特征网格。解压（推理）时需要加载此文件。

-   **训练预览图 (test_images):**
    -   保存位置: `test_images/` 目录。
    -   内容: 这些是在训练过程中自动生成的预览图片，用于监控训练进度和模型收敛情况。它们展示了模型在训练过程中对随机采样的纹理切片的预测结果。这不是最终的解压结果。