#!/usr/bin/env python3
"""
YOLO 模型訓練腳本

此腳本提供便捷的訓練指令和參數配置。

使用方式:
    python train.py                          # 使用預設參數
    python train.py --model yolov8s.pt       # 使用較大模型
    python train.py --epochs 200 --batch 8   # 自訂參數
"""

import argparse
import os
from pathlib import Path


def train(
    data: str = "dataset/data.yaml",
    model: str = "yolov8n.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 50,
    device: str = "0",
    project: str = "runs/detect",
    name: str = "medical_doc",
):
    """
    執行 YOLO 訓練
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("錯誤: 請先安裝 ultralytics")
        print("  pip install ultralytics")
        return
    
    # 檢查資料集
    data_path = Path(data)
    if not data_path.exists():
        print(f"錯誤: 找不到資料集設定檔 {data}")
        print("請先執行 prepare_dataset.py 準備資料集")
        return
    
    print("=" * 60)
    print("🏥 醫療單據 YOLO 訓練")
    print("=" * 60)
    print(f"  模型:     {model}")
    print(f"  資料集:   {data}")
    print(f"  輪數:     {epochs}")
    print(f"  圖片尺寸: {imgsz}")
    print(f"  批次大小: {batch}")
    print(f"  裝置:     {device}")
    print("=" * 60)
    
    # 載入模型
    yolo = YOLO(model)
    
    # 開始訓練
    results = yolo.train(
        data=str(data_path.absolute()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        verbose=True,
        plots=True,
    )
    
    print("\n" + "=" * 60)
    print("✅ 訓練完成！")
    print("=" * 60)
    print(f"最佳模型: {project}/{name}/weights/best.pt")
    print(f"最後模型: {project}/{name}/weights/last.pt")
    print("\n下一步:")
    print(f"  # 驗證模型")
    print(f"  yolo detect val model={project}/{name}/weights/best.pt data={data}")
    print(f"\n  # 測試推論")
    print(f"  yolo detect predict model={project}/{name}/weights/best.pt source=test.jpg")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="YOLO 模型訓練")
    parser.add_argument("--data", default="dataset/data.yaml", help="資料集設定檔路徑")
    parser.add_argument("--model", default="yolov8n.pt", 
                        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
                        help="預訓練模型")
    parser.add_argument("--epochs", type=int, default=100, help="訓練輪數")
    parser.add_argument("--imgsz", type=int, default=640, help="圖片尺寸")
    parser.add_argument("--batch", type=int, default=16, help="批次大小")
    parser.add_argument("--patience", type=int, default=50, help="提早停止等待輪數")
    parser.add_argument("--device", default="0", help="運算裝置 (0, 1, 2... 或 cpu)")
    parser.add_argument("--project", default="runs/detect", help="專案輸出目錄")
    parser.add_argument("--name", default="medical_doc", help="實驗名稱")
    
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
