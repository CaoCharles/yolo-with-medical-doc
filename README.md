# 🏥 醫療單據標註與 YOLO 訓練系統

基於 **Label Studio** 和 **YOLOv8** 的醫療文件自動標註與物件偵測訓練系統。

---

## 📋 目錄

1. [專案架構](#專案架構)
2. [系統需求](#系統需求)
3. [快速開始](#快速開始)
4. [Label Studio 使用說明](#label-studio-使用說明)
5. [模型訓練流程](#模型訓練流程)
6. [API 參考](#api-參考)
7. [常見問題](#常見問題)

---

## 🏗️ 專案架構

```
yolo-with-medical-doc/
├── docker-compose.yml          # Docker 服務編排
├── ml_backend/                  # ML Backend 服務
│   ├── Dockerfile
│   ├── model.py                 # YOLOv8 模型預測邏輯
│   └── requirements.txt
├── scripts/                     # 訓練相關腳本
│   ├── export_annotations.py   # 匯出標註資料
│   ├── prepare_dataset.py      # 準備訓練資料集
│   └── train.py                # 訓練腳本
├── dataset/                     # 訓練資料集（匯出後產生）
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── data.yaml
├── docs/                        # 文件與截圖
└── README.md
```

### 系統架構圖

```mermaid
graph TB
    subgraph Docker Environment
        LS[Label Studio<br/>:8080]
        ML[ML Backend<br/>:9090]
        DB[(PostgreSQL<br/>:5432)]
    end
    
    subgraph Training Pipeline
        EXP[匯出標註]
        PREP[準備資料集]
        TRAIN[YOLO 訓練]
        MODEL[trained_model.pt]
    end
    
    USER((使用者)) --> LS
    LS --> DB
    LS <--> ML
    ML --> YOLO[YOLOv8 預測]
    
    LS --> EXP
    EXP --> PREP
    PREP --> TRAIN
    TRAIN --> MODEL
    MODEL -.-> ML
```

---

## 💻 系統需求

| 項目 | 最低需求 | 建議配置 |
|------|----------|----------|
| Docker | 20.10+ | 24.0+ |
| Docker Compose | 2.0+ | 2.20+ |
| RAM | 8GB | 16GB+ |
| GPU（訓練用） | - | NVIDIA RTX 3060+ |
| 硬碟空間 | 10GB | 50GB+ |

---

## 🚀 快速開始

### 1. 啟動服務

```bash
# 複製專案
git clone <repository-url>
cd yolo-with-medical-doc

# 啟動所有服務
docker compose up -d

# 確認服務狀態
docker compose ps
```

### 2. 存取服務

| 服務 | URL | 說明 |
|------|-----|------|
| Label Studio | http://localhost:8080 | 標註界面 |
| ML Backend | http://localhost:9095 | 預測 API |

### 3. 登入資訊

```
Email:    test@gmail.com
Password: testtest123
```

### 4. 停止服務

```bash
docker compose down
```

---

## 🏷️ Label Studio 使用說明

### 步驟 1：建立專案

1. 登入後點擊 **Create Project**
2. 輸入專案名稱（如：醫療單據標註）
3. 點擊 **Create**

### 步驟 2：設定標籤界面

前往 **Settings** → **Labeling Interface**，貼上以下設定：

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="醫療院所名稱" background="#FF6B6B"/>
    <Label value="患者姓名" background="#4ECDC4"/>
    <Label value="就診日期" background="#45B7D1"/>
    <Label value="診斷" background="#96CEB4"/>
    <Label value="處方藥品" background="#FFEAA7"/>
    <Label value="費用" background="#DDA0DD"/>
    <Label value="醫師簽章" background="#98D8C8"/>
    <Label value="其他重要資訊" background="#F7DC6F"/>
  </RectangleLabels>
</View>
```

### 步驟 3：連接 ML Backend

1. 前往 **Settings** → **Model**
2. 點擊 **Add Model**
3. 輸入 URL：`http://ml-backend:9090`
4. 點擊 **Validate and Save**

![ML Backend 連接成功](docs/ml_backend_connected.png)

### 步驟 4：設定本地儲存

1. 前往 **Settings** → **Cloud Storage**
2. 點擊 **Add Source Storage**
3. 選擇 **Local Files**
4. 設定路徑：`/label-studio/data/images`
5. 點擊 **Test Connection** → **Add Storage**
6. 點擊 **Sync Storage** 同步檔案

![儲存設定](docs/storage_configured.png)

### 步驟 5：開始標註

1. 回到專案首頁
2. 點擊任一 Task 進入標註界面
3. 選擇底部的標籤，在圖片上拖曳畫框
4. 完成後點擊 **Submit**

![標註界面](docs/labeling_interface.png)

### 標註操作技巧

| 操作 | 說明 |
|------|------|
| 點擊標籤 + 拖曳 | 建立新標註 |
| 點擊標註 + Delete | 刪除標註 |
| 滾輪 | 縮放圖片 |
| 拖曳圖片 | 平移視角 |
| Ctrl+Z | 復原 |

---

## 🎯 模型訓練流程

### 步驟 1：匯出標註資料

在 Label Studio 中：

1. 前往專案頁面
2. 點擊 **Export**
3. 選擇 **YOLO** 格式
4. 下載 ZIP 檔案

或使用 API：

```bash
curl -X GET "http://localhost:8080/api/projects/1/export?exportType=YOLO" \
  -H "Authorization: Token YOUR_TOKEN" \
  -o annotations.zip
```

### 步驟 2：準備資料集

解壓縮並整理資料：

```bash
# 解壓縮
unzip annotations.zip -d raw_data

# 執行準備腳本（建議自行建立）
python scripts/prepare_dataset.py --input raw_data --output dataset --split 0.8
```

資料集結構：

```
dataset/
├── images/
│   ├── train/          # 80% 訓練圖片
│   └── val/            # 20% 驗證圖片
├── labels/
│   ├── train/          # 對應的標註檔
│   └── val/
└── data.yaml           # 資料集設定
```

### 步驟 3：建立 data.yaml

```yaml
# dataset/data.yaml
path: ./dataset
train: images/train
val: images/val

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
```

### 步驟 4：執行訓練

```bash
# 安裝 ultralytics
pip install ultralytics

# 開始訓練
yolo detect train \
  data=dataset/data.yaml \
  model=yolov8n.pt \
  epochs=100 \
  imgsz=640 \
  batch=16 \
  patience=50 \
  device=0
```

### 訓練參數說明

| 參數 | 說明 | 建議值 |
|------|------|--------|
| `model` | 預訓練模型 | `yolov8n.pt`（快速）/ `yolov8s.pt`（平衡） |
| `epochs` | 訓練輪數 | 100-300 |
| `imgsz` | 圖片尺寸 | 640 或 1280（文件建議用大尺寸） |
| `batch` | 批次大小 | 8-32（依 GPU 記憶體調整） |
| `patience` | 提早停止 | 50（防止過擬合） |
| `device` | 運算裝置 | `0`（GPU）或 `cpu` |

### 步驟 5：驗證模型

```bash
# 驗證模型效能
yolo detect val model=runs/detect/train/weights/best.pt data=dataset/data.yaml

# 測試推論
yolo detect predict model=runs/detect/train/weights/best.pt source=test_image.jpg
```

### 步驟 6：部署模型

將訓練好的模型複製回 ML Backend：

```bash
# 複製最佳模型
cp runs/detect/train/weights/best.pt ml_backend/models/medical_doc.pt

# 重新啟動 ML Backend
docker compose restart ml-backend
```

---

## 🔌 API 參考

### Label Studio API

```bash
# 取得 API Token
# 在 Label Studio 中：Account → Personal Access Token

# 列出專案
curl -X GET "http://localhost:8080/api/projects/" \
  -H "Authorization: Token YOUR_TOKEN"

# 匯出標註
curl -X GET "http://localhost:8080/api/projects/1/export?exportType=YOLO" \
  -H "Authorization: Token YOUR_TOKEN" \
  -o annotations.zip
```

### ML Backend API

```bash
# 健康檢查
curl http://localhost:9095/health

# 預測（內部使用）
curl -X POST "http://localhost:9095/predict" \
  -H "Content-Type: application/json" \
  -d '{"tasks": [{"data": {"image": "/data/local-files/?d=images/test.jpg"}}]}'
```

---

## ❓ 常見問題

### Q1: Label Studio 無法連接 ML Backend？

確認：
1. ML Backend 容器是否運行：`docker ps | grep ml`
2. 使用內部網路名稱：`http://ml-backend:9090`（非 localhost）

### Q2: 本地儲存無法同步？

確認路徑設定：
- 路徑必須是 `/label-studio/data` 的子目錄
- 例如：`/label-studio/data/images`

### Q3: 訓練時 GPU 記憶體不足？

降低 batch size：
```bash
yolo detect train data=data.yaml model=yolov8n.pt batch=8
```

### Q4: 模型準確度不高？

1. 增加訓練資料（建議 100+ 張）
2. 使用更大的模型（yolov8s 或 yolov8m）
3. 增加 epochs
4. 使用更大的 imgsz（如 1280）

---

## 📊 訓練資料建議

| 類別數 | 最少圖片數 | 建議圖片數 |
|--------|------------|------------|
| 1-5 類 | 50 張 | 200+ 張 |
| 6-10 類 | 100 張 | 500+ 張 |
| 10+ 類 | 200 張 | 1000+ 張 |

---

## 📝 授權

MIT License

---

## 🤝 貢獻

歡迎提交 Issue 和 Pull Request！
