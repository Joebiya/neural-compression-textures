import os
import sys
import time
import signal
import argparse
import requests
import zipfile
from typing import Optional, List, Dict, Tuple
from tqdm import tqdm


# ============================================================================
# Configuration and Constants
# ============================================================================

AMBIENTCG_API_URL = "https://ambientcg.com/api/v2/full_json"
DEFAULT_RESOLUTION = "1K"
DEFAULT_FORMAT_PRIORITY = ["PNG"]
DEFAULT_DEST_FOLDER = "ambientCG_Textures"
REQUEST_DELAY = 1.0  # seconds between API requests
MAX_RETRIES = 3
RETRY_DELAYS = [1, 2, 4]  # seconds


# ============================================================================
# Global Statistics
# ============================================================================

class Statistics:
    def __init__(self):
        self.success_count = 0
        self.skip_existing_count = 0
        self.skip_hdri_count = 0
        self.skip_no_format_count = 0
        self.fail_count = 0
        self.interrupted = False

    def print_summary(self):
        print("\n" + "="*60)
        print("下载统计摘要")
        print("="*60)
        print(f"✅ 成功下载: {self.success_count}")
        print(f"⏭️  跳过（已存在）: {self.skip_existing_count}")
        print(f"⏭️  跳过（HDRI）: {self.skip_hdri_count}")
        print(f"⏭️  跳过（无可用格式）: {self.skip_no_format_count}")
        print(f"❌ 失败: {self.fail_count}")
        if self.interrupted:
            print(f"⚠️  用户中断")
        print("="*60)


stats = Statistics()


# ============================================================================
# Signal Handler for Graceful Shutdown
# ============================================================================

def signal_handler(sig, frame):
    print("\n\n⚠️  检测到用户中断 (Ctrl+C)，正在清理并退出...")
    stats.interrupted = True
    stats.print_summary()
    sys.exit(0)


signal.signal(signal.SIGINT, signal_handler)


# ============================================================================
# Task 1: ambientCG API Client
# ============================================================================

def fetch_ambientcg_assets(max_retries: int = MAX_RETRIES) -> Optional[List[Dict]]:
    """
    Fetch asset list from ambientCG official API with pagination support.
    
    Returns:
        List of asset dictionaries, or None if failed
    """
    print("正在从 ambientCG 官方 API 获取资源列表...")
    
    all_assets = []
    offset = 0
    limit = 100  # API default limit per request
    
    while True:
        for attempt in range(max_retries):
            try:
                # IMPORTANT: Must include downloadData parameter to get download links
                url = f"{AMBIENTCG_API_URL}?include=downloadData&limit={limit}&offset={offset}"
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if 'foundAssets' not in data:
                    print("❌ API 响应格式异常：缺少 'foundAssets' 字段")
                    return None if not all_assets else all_assets
                
                assets = data['foundAssets']
                total_results = data.get('numberOfResults', 0)
                
                if not assets:
                    # No more assets to fetch
                    break
                
                all_assets.extend(assets)
                
                # Show progress
                if offset == 0:
                    print(f"   总资源数: {total_results}")
                print(f"   已获取: {len(all_assets)}/{total_results}")
                
                # Check if we've fetched all assets
                if len(all_assets) >= total_results:
                    break
                
                offset += limit
                time.sleep(0.5)  # Small delay between pagination requests
                break  # Break retry loop on success
                
            except requests.RequestException as e:
                wait_time = RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)]
                print(f"⚠️  API 请求失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    print(f"   等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    print("❌ API 请求失败，已达到最大重试次数")
                    return all_assets if all_assets else None
            except Exception as e:
                print(f"❌ 解析 API 响应时出错: {e}")
                return all_assets if all_assets else None
        else:
            # Retry loop exhausted
            break
        
        # Check if we should continue pagination
        if not assets or len(all_assets) >= total_results:
            break
    
    if all_assets:
        print(f"✅ 成功获取 {len(all_assets)} 个资源")
        return all_assets
    else:
        print("❌ 未能获取任何资源")
        return None


# ============================================================================
# Task 2: Download Link Selection Logic
# ============================================================================

def select_download_url(asset: Dict, resolution: str, format_priority: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """
    Select the best download URL based on resolution and format priority.
    
    Args:
        asset: Asset dictionary from API
        resolution: Target resolution (e.g., "2K", "1K", "4K")
        format_priority: List of formats in priority order (e.g., ["PNG", "EXR", "JPG"])
    
    Returns:
        Tuple of (download_url, selected_format) or (None, None) if not found
    """
    download_folders = asset.get('downloadFolders', {})
    
    # Check if download_folders is None or empty
    if not download_folders:
        return None, None
    
    # Navigate the nested structure: downloadFolders -> default -> downloadFiletypeCategories -> zip -> downloads
    try:
        default_folder = download_folders.get('default', {})
        filetype_categories = default_folder.get('downloadFiletypeCategories', {})
        zip_category = filetype_categories.get('zip', {})
        downloads = zip_category.get('downloads', [])
        
        if not downloads:
            return None, None
        
        # Try each format in priority order
        for fmt in format_priority:
            # Look for exact match: resolution + format
            target_attribute = f"{resolution}-{fmt}"
            for download in downloads:
                if download.get('attribute') == target_attribute:
                    return download.get('downloadLink'), fmt
        
        # If exact match not found, try without resolution constraint (use any resolution with preferred format)
        for fmt in format_priority:
            for download in downloads:
                attribute = download.get('attribute', '')
                if fmt in attribute.upper():
                    return download.get('downloadLink'), fmt
        
        return None, None
        
    except Exception as e:
        # If structure is unexpected, return None
        return None, None


# ============================================================================
# Task 4: Download and Extract Logic
# ============================================================================

def download_file(url: str, dest_path: str, asset_id: str) -> bool:
    """
    Download a file from URL to destination path with progress bar.
    
    Args:
        url: Download URL
        dest_path: Destination file path
        asset_id: Asset ID for logging
    
    Returns:
        True if successful, False otherwise
    """
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(dest_path, 'wb') as f:
            if total_size > 0:
                with tqdm(total=total_size, unit='B', unit_scale=True, 
                         desc=f"  下载 {asset_id}", leave=False) as pbar:
                    for chunk in response.iter_content(chunk_size=1024*1024):  # 1MB chunks
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            else:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
        
        return True
        
    except requests.RequestException as e:
        print(f"  ❌ 下载失败: {e}")
        return False
    except OSError as e:
        print(f"  ❌ 文件写入失败（可能磁盘空间不足）: {e}")
        return False
    except Exception as e:
        print(f"  ❌ 下载时发生未知错误: {e}")
        return False


def extract_and_validate_zip(zip_path: str, extract_path: str, asset_id: str) -> bool:
    """
    Extract and validate ZIP file.
    
    Args:
        zip_path: Path to ZIP file
        extract_path: Extraction destination
        asset_id: Asset ID for logging
    
    Returns:
        True if successful, False otherwise
    """
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        return True
        
    except zipfile.BadZipFile:
        print(f"  ❌ ZIP 文件损坏: {asset_id}")
        return False
    except Exception as e:
        print(f"  ❌ 解压失败: {e}")
        return False


# ============================================================================
# Task 7: Texture Map Renaming Logic
# ============================================================================

def process_texture_files(extract_path: str, asset_id: str):
    """
    Rename texture maps to standardized names and remove unwanted files.
    
    Args:
        extract_path: Path to extracted files
        asset_id: Asset ID for identification
    """
    for root, dirs, files in os.walk(extract_path):
        for file in files:
            file_lower = file.lower()
            file_name_no_ext = os.path.splitext(file)[0]
            ext = os.path.splitext(file)[1]
            
            # Check if it's an image file
            is_image = file_lower.endswith(('.jpg', '.png', '.webp', '.tga', '.exr'))
            is_preview = "preview" in file_lower
            is_sphere = (file_name_no_ext.lower() == asset_id.lower())
            has_no_map_type = ("_" not in file_name_no_ext)
            is_normal_dx = "normaldx" in file_lower
            
            file_full_path = os.path.join(root, file)
            
            # Process valid texture maps
            if is_image and not (is_preview or is_sphere or has_no_map_type or is_normal_dx):
                new_name = None
                
                # Map type identification
                if "color" in file_lower:
                    new_name = "color"
                elif "normalgl" in file_lower:
                    new_name = "normal"
                elif "roughness" in file_lower:
                    new_name = "roughness"
                elif "metalness" in file_lower:
                    new_name = "metalness"
                elif "displacement" in file_lower:
                    new_name = "displacement"
                elif "ambientocclusion" in file_lower:
                    new_name = "ao"
                
                # Rename if type identified
                if new_name:
                    target_path = os.path.join(root, new_name + ext)
                    if file_full_path != target_path:
                        try:
                            os.rename(file_full_path, target_path)
                        except Exception as e:
                            print(f"  ⚠️  重命名失败 {file} -> {new_name}{ext}: {e}")
                else:
                    # Remove unrecognized texture files
                    try:
                        os.remove(file_full_path)
                    except Exception:
                        pass
            else:
                # Remove preview, sphere, normalDX, and other unwanted files
                if os.path.exists(file_full_path):
                    try:
                        os.remove(file_full_path)
                    except Exception:
                        pass


# ============================================================================
# Main Processing Function
# ============================================================================

def process_ambientcg_textures(dest_folder: str, resolution: str, format_priority: List[str], limit: Optional[int] = None):
    """
    Main function to download and process ambientCG textures.
    
    Args:
        dest_folder: Destination folder for downloaded textures
        resolution: Target resolution (e.g., "2K")
        format_priority: List of formats in priority order
        limit: Maximum number of assets to successfully download (None for unlimited)
    """
    # Create destination folder
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
    
    # Fetch asset list from API
    assets = fetch_ambientcg_assets()
    if not assets:
        print("❌ 无法获取资源列表，退出")
        return
    
    total_assets = len(assets)
    print(f"\n开始处理资源（总共 {total_assets} 个可用）...")
    if limit and limit > 0:
        print(f"目标: 成功下载 {limit} 个纹理")
    print(f"配置: 分辨率={resolution}, 格式优先级={','.join(format_priority)}\n")
    
    # Process each asset until limit is reached
    processed_count = 0
    for asset in tqdm(assets, desc="总体进度"):
        asset_id = asset.get('assetId')
        if not asset_id:
            continue
        
        # Task 6: Filter HDRI
        tags = asset.get('tags', [])
        if any("HDRI" in str(tag).upper() for tag in tags):
            stats.skip_hdri_count += 1
            continue
        
        extract_path = os.path.join(dest_folder, asset_id)
        
        # Task 5: Resume capability - skip if already exists
        if os.path.exists(extract_path) and os.listdir(extract_path):
            stats.skip_existing_count += 1
            continue
        
        # Task 2: Select download URL
        download_url, selected_format = select_download_url(asset, resolution, format_priority)
        
        if not download_url:
            stats.skip_no_format_count += 1
            tqdm.write(f"⏭️  {asset_id}: 无可用格式")
            continue
        
        if selected_format != format_priority[0]:
            tqdm.write(f"⚠️  {asset_id}: PNG 不可用，使用 {selected_format}")
        
        zip_path = os.path.join(dest_folder, f"{asset_id}_temp.zip")
        
        try:
            # Download
            tqdm.write(f"📥 {asset_id} ({selected_format})")
            if not download_file(download_url, zip_path, asset_id):
                stats.fail_count += 1
                if os.path.exists(zip_path):
                    os.remove(zip_path)
                continue
            
            # Extract
            if not os.path.exists(extract_path):
                os.makedirs(extract_path)
            
            if not extract_and_validate_zip(zip_path, extract_path, asset_id):
                stats.fail_count += 1
                if os.path.exists(zip_path):
                    os.remove(zip_path)
                continue
            
            # Process texture files
            process_texture_files(extract_path, asset_id)
            
            # Clean up temp ZIP
            if os.path.exists(zip_path):
                os.remove(zip_path)
            
            stats.success_count += 1
            processed_count += 1
            
            # Check if limit reached
            if limit and limit > 0 and stats.success_count >= limit:
                tqdm.write(f"\n✅ 已成功下载 {limit} 个纹理，达到目标数量")
                break
            
            # Rate limiting
            time.sleep(REQUEST_DELAY)
            
        except KeyboardInterrupt:
            # Graceful shutdown handled by signal handler
            if os.path.exists(zip_path):
                os.remove(zip_path)
            raise
            
        except Exception as e:
            stats.fail_count += 1
            tqdm.write(f"  ❌ 处理 {asset_id} 时出错: {e}")
            # Clean up temp files
            if os.path.exists(zip_path):
                try:
                    os.remove(zip_path)
                except Exception:
                    pass
            continue
    
    # Print final statistics
    stats.print_summary()


# ============================================================================
# Task 3: Command Line Interface
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="从 ambientCG 官网下载 PNG 格式纹理贴图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python download_dataset.py
  python download_dataset.py --resolution 4K
  python download_dataset.py --resolution 1K --format-priority PNG,JPG
  python download_dataset.py --dest-folder my_textures
  python download_dataset.py --limit 10
  python download_dataset.py --limit 50 --resolution 2K
        """
    )
    
    parser.add_argument(
        '--resolution',
        type=str,
        default=DEFAULT_RESOLUTION,
        help=f'目标分辨率 (例如: 1K, 2K, 4K) [默认: {DEFAULT_RESOLUTION}]'
    )
    
    parser.add_argument(
        '--format-priority',
        type=str,
        default=','.join(DEFAULT_FORMAT_PRIORITY),
        help=f'格式优先级，用逗号分隔 [默认: {",".join(DEFAULT_FORMAT_PRIORITY)}]'
    )
    
    parser.add_argument(
        '--dest-folder',
        type=str,
        default=DEFAULT_DEST_FOLDER,
        help=f'输出目录 [默认: {DEFAULT_DEST_FOLDER}]'
    )
    
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='限制成功下载的资源数量（脚本会持续处理直到下载成功指定数量）[默认: 无限制]'
    )
    
    args = parser.parse_args()
    
    # Parse format priority
    format_priority = [fmt.strip().upper() for fmt in args.format_priority.split(',')]
    
    # Print configuration
    print("="*60)
    print("ambientCG 纹理下载工具")
    print("="*60)
    print(f"分辨率: {args.resolution}")
    print(f"格式优先级: {' > '.join(format_priority)}")
    print(f"输出目录: {args.dest_folder}")
    if args.limit:
        print(f"下载目标: 成功下载 {args.limit} 个纹理")
    else:
        print(f"下载目标: 下载所有可用纹理")
    print("="*60 + "\n")
    
    # Start processing
    process_ambientcg_textures(args.dest_folder, args.resolution, format_priority, args.limit)


if __name__ == "__main__":
    main()