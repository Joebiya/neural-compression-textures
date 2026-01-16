import os
import requests
from datasets import load_dataset
from tqdm import tqdm

def download_textures(dest_folder="ambientCG_Textures", limit=10):
    # 1. 加载数据集元数据
    print("正在加载数据集元数据...")
    dataset = load_dataset("nyuuzyou/ambientcg", split="train")
    
    # 2. 创建保存目录
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)

    download_count = 0
    
    # 3. 遍历并过滤
    for item in tqdm(dataset):
        if download_count >= limit:
            break
            
        # 过滤逻辑：排除包含 "HDRI" 标签的条目，只保留纹理
        tags = item.get('tags', [])
        is_hdri = any("HDRI" in tag.upper() for tag in tags)
        
        if not is_hdri:
            file_url = item['download_url']
            # 从 URL 中提取文件名 (例如 Bricks102_1K-JPG.zip)
            file_name = file_url.split("file=")[-1] if "file=" in file_url else f"{item['id']}.zip"
            save_path = os.path.join(dest_folder, file_name)
            
            # 执行下载
            try:
                response = requests.get(file_url, stream=True)
                if response.status_code == 200:
                    with open(save_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                    download_count += 1
                else:
                    print(f"无法下载: {item['id']}, 状态码: {response.status_code}")
            except Exception as e:
                print(f"处理 {item['id']} 时出错: {e}")

    print(f"\n下载完成！共下载 {download_count} 组纹理贴图。")

if __name__ == "__main__":
    # limit 设置为你想要下载的数量，设置为 float('inf') 则下载全部纹理
    download_textures(limit=5)