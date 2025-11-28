import os
import shutil
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from functools import partial

def process_timestamp(timestamp, wide_dir, raw_jpg_dir):
    """处理单个时间戳的图像转换"""
    timestamp_dir = os.path.join(wide_dir, timestamp)
    image_path = os.path.join(timestamp_dir, "image.png")
    
    # 将image.png转换为jpg并保存到raw_jpg目录
    if os.path.exists(image_path):
        img = Image.open(image_path)
        # 如果是RGBA模式，转换为RGB
        if img.mode == 'RGBA':
            img = img.convert('RGB')
        jpg_filename = f"{timestamp}.jpg"
        jpg_path = os.path.join(raw_jpg_dir, jpg_filename)
        img.save(jpg_path, 'JPEG')

def process_obj_id(obj_id, base_dir):
    """处理单个对象ID的所有图像"""
    obj_dir = os.path.join(base_dir, obj_id)
    wide_dir = os.path.join(obj_dir, "wide")
    raw_jpg_dir = os.path.join(obj_dir, "raw_jpg")
    
    # 创建raw_jpg目录
    os.makedirs(raw_jpg_dir, exist_ok=True)
    
    if not os.path.exists(wide_dir):
        return
    
    timestampts = os.listdir(wide_dir)
    
    # 使用线程池并行处理时间戳
    with ThreadPoolExecutor(max_workers=4) as executor:
        process_func = partial(process_timestamp, wide_dir=wide_dir, raw_jpg_dir=raw_jpg_dir)
        executor.map(process_func, timestampts)

base_dir = "/root/autodl-tmp/hubin/ml-cubifyanything/data/organize_with_objid_new"
obj_ids = os.listdir(base_dir)

# 使用进程池并行处理对象ID
with ProcessPoolExecutor(max_workers=2) as executor:
    process_func = partial(process_obj_id, base_dir=base_dir)
    executor.map(process_func, obj_ids)
