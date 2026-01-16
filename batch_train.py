import os
import subprocess
import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="批量训练 NTC 模型 (Batch train NTC models).")
    parser.add_argument("--root_dir", type=str, required=True, help="包含多个纹理子文件夹的根目录路径 (Path to the directory containing texture subfolders).")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖默认的训练轮数 (Override default epochs).")
    args = parser.parse_args()

    if not os.path.isdir(args.root_dir):
        print(f"错误: 目录 {args.root_dir} 不存在。")
        return

    # 获取所有子文件夹
    subdirs = [d for d in os.listdir(args.root_dir) if os.path.isdir(os.path.join(args.root_dir, d))]
    
    if not subdirs:
        print(f"在 {args.root_dir} 中未找到子文件夹。")
        return

    print(f"发现 {len(subdirs)} 个纹理集，准备开始批量训练...")

    for i, item in enumerate(subdirs):
        item_path = os.path.join(args.root_dir, item)
        
        # 使用文件夹名作为模型名称
        model_name = f"{item}_compressed"
        
        print(f"\n[{i+1}/{len(subdirs)}] 正在处理: {item}")
        print(f"  - 路径: {item_path}")
        print(f"  - 模型名称: {model_name}")

        # 构建命令
        # 注意：这里使用 hydra 的语法覆盖配置
        cmd = [
            sys.executable, "train.py",  # 使用当前的 python 解释器
            f"dataset.image_path={item_path}",
            f"name={model_name}"
        ]

        # 如果指定了 epoch，则添加到命令中
        if args.epochs:
            cmd.append(f"trainer.epochs={args.epochs}")

        try:
            # 运行训练脚本
            subprocess.run(cmd, check=True)
            print(f"✅ {item} 训练完成!")
        except subprocess.CalledProcessError as e:
            print(f"❌ {item} 训练失败，错误代码: {e.returncode}")
            # 可以选择在这里 continue 继续下一个，或者 return 停止
            continue

if __name__ == "__main__":
    main()
