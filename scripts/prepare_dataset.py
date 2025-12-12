#!/usr/bin/env python3
"""
準備 YOLO 訓練資料集

此腳本將 Label Studio 匯出的 YOLO 格式資料整理成訓練用的資料集結構。

使用方式:
    python prepare_dataset.py --input <匯出資料夾> --output <輸出資料夾> --split 0.8
"""

import os
import shutil
import random
import argparse
from pathlib import Path


def prepare_dataset(input_dir: str, output_dir: str, train_split: float = 0.8):
    """
    準備 YOLO 訓練資料集
    
    Args:
        input_dir: Label Studio 匯出的資料夾路徑
        output_dir: 輸出資料夾路徑  
        train_split: 訓練集比例 (0.0-1.0)
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # 建立輸出目錄
    dirs = [
        output_path / "images" / "train",
        output_path / "images" / "val",
        output_path / "labels" / "train",
        output_path / "labels" / "val",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    
    # 尋找圖片和標籤
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images_dir = input_path / "images"
    labels_dir = input_path / "labels"
    
    if not images_dir.exists():
        images_dir = input_path
    if not labels_dir.exists():
        labels_dir = input_path
    
    # 收集所有圖片
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_dir.glob(f"*{ext}"))
        image_files.extend(images_dir.glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"錯誤: 在 {images_dir} 中找不到圖片檔案")
        return
    
    print(f"找到 {len(image_files)} 張圖片")
    
    # 隨機打亂並分割
    random.shuffle(image_files)
    split_idx = int(len(image_files) * train_split)
    train_images = image_files[:split_idx]
    val_images = image_files[split_idx:]
    
    print(f"訓練集: {len(train_images)} 張")
    print(f"驗證集: {len(val_images)} 張")
    
    # 複製檔案
    def copy_files(images, split_name):
        for img_path in images:
            # 複製圖片
            dst_img = output_path / "images" / split_name / img_path.name
            shutil.copy2(img_path, dst_img)
            
            # 複製對應的標籤檔
            label_name = img_path.stem + ".txt"
            label_path = labels_dir / label_name
            if label_path.exists():
                dst_label = output_path / "labels" / split_name / label_name
                shutil.copy2(label_path, dst_label)
            else:
                print(f"警告: 找不到標籤檔 {label_path}")
    
    copy_files(train_images, "train")
    copy_files(val_images, "val")
    
    # 建立 data.yaml
    data_yaml = f"""# YOLO 資料集設定檔
# 自動產生於 {Path(__file__).name}

path: {output_path.absolute()}
train: images/train
val: images/val

# 類別定義
names:
  0: 醫療院所名稱
  1: 患者姓名
  2: 就診日期
  3: 診斷
  4: 處方藥品
  5: 費用
  6: 醫師簽章
  7: 其他重要資訊

nc: 8  # 類別數量
"""
    
    yaml_path = output_path / "data.yaml"
    yaml_path.write_text(data_yaml, encoding="utf-8")
    print(f"\n已建立 {yaml_path}")
    
    print("\n✅ 資料集準備完成！")
    print(f"\n下一步，執行訓練:")
    print(f"  yolo detect train data={yaml_path} model=yolov8n.pt epochs=100")


def main():
    parser = argparse.ArgumentParser(description="準備 YOLO 訓練資料集")
    parser.add_argument("--input", "-i", required=True, help="Label Studio 匯出的資料夾路徑")
    parser.add_argument("--output", "-o", default="dataset", help="輸出資料夾路徑")
    parser.add_argument("--split", "-s", type=float, default=0.8, help="訓練集比例 (預設 0.8)")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子")
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    prepare_dataset(args.input, args.output, args.split)


if __name__ == "__main__":
    main()
