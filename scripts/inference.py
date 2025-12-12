#!/usr/bin/env python3
"""
推論腳本 - 使用訓練好的模型進行預測

使用方式:
    python inference.py --model runs/detect/medical_doc/weights/best.pt --source test.jpg
    python inference.py --model best.pt --source images_folder/
    python inference.py --model best.pt --source test.jpg --save-txt
"""

import argparse
from pathlib import Path


def inference(
    model: str,
    source: str,
    imgsz: int = 640,
    conf: float = 0.25,
    save: bool = True,
    save_txt: bool = False,
    show: bool = False,
    device: str = "0",
):
    """
    執行模型推論
    
    Args:
        model: 模型權重路徑
        source: 輸入來源 (圖片/資料夾/影片)
        imgsz: 圖片尺寸
        conf: 信心閾值
        save: 是否儲存結果圖片
        save_txt: 是否儲存標籤檔
        show: 是否顯示結果
        device: 運算裝置
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("錯誤: 請先安裝 ultralytics")
        print("  pip install ultralytics")
        return
    
    # 檢查模型
    model_path = Path(model)
    if not model_path.exists():
        print(f"錯誤: 找不到模型 {model}")
        return
    
    # 檢查來源
    source_path = Path(source)
    if not source_path.exists():
        print(f"錯誤: 找不到輸入來源 {source}")
        return
    
    print("=" * 60)
    print("🔍 醫療單據偵測推論")
    print("=" * 60)
    print(f"  模型:     {model}")
    print(f"  來源:     {source}")
    print(f"  信心閾值: {conf}")
    print("=" * 60)
    
    # 載入模型
    yolo = YOLO(model)
    
    # 執行推論
    results = yolo.predict(
        source=source,
        imgsz=imgsz,
        conf=conf,
        save=save,
        save_txt=save_txt,
        show=show,
        device=device,
    )
    
    # 輸出結果
    print("\n" + "=" * 60)
    print("📊 偵測結果")
    print("=" * 60)
    
    class_names = {
        0: "醫療院所名稱",
        1: "患者姓名",
        2: "就診日期",
        3: "診斷",
        4: "處方藥品",
        5: "費用",
        6: "醫師簽章",
        7: "其他重要資訊",
    }
    
    for result in results:
        print(f"\n圖片: {result.path}")
        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf_val = box.conf.item()
                cls_name = class_names.get(cls_id, f"類別{cls_id}")
                print(f"  ✓ {cls_name}: {conf_val:.2%}")
        else:
            print("  （未偵測到物件）")
    
    if save:
        print(f"\n結果已儲存至: runs/detect/predict/")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="YOLO 推論")
    parser.add_argument("--model", "-m", required=True, help="模型權重路徑")
    parser.add_argument("--source", "-s", required=True, help="輸入來源")
    parser.add_argument("--imgsz", type=int, default=640, help="圖片尺寸")
    parser.add_argument("--conf", type=float, default=0.25, help="信心閾值")
    parser.add_argument("--save", action="store_true", default=True, help="儲存結果")
    parser.add_argument("--save-txt", action="store_true", help="儲存標籤檔")
    parser.add_argument("--show", action="store_true", help="顯示結果")
    parser.add_argument("--device", default="0", help="運算裝置")
    
    args = parser.parse_args()
    inference(
        model=args.model,
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        save=args.save,
        save_txt=args.save_txt,
        show=args.show,
        device=args.device,
    )


if __name__ == "__main__":
    main()
