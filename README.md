无人机视角智慧化移动工具 施工工地机械车辆检测数据集，叉车、塔吊等多种工程机械，图片清晰标注，适合目标检测模型训练。数据集已标注好，可以直接使用，支持多种格式输出。2000多张YOLO格式数据集 



类别为：

压路机
叉车
吊塔
塔吊
大型吊车
挖掘机
推土机
斗臂车
混凝土搅拌车
重型运输车辆



以下是针对该数据集的完整训练与推理方案，包含：

- 数据集结构说明  
- `data.yaml` 配置文件  
- **YOLOv8 详细训练代码（11类工程机械）**  
- **验证、推理、模型导出代码**  
- 性能优化建议  

---

## 🚧 施工工地机械车辆检测数据集概览

| 项目 | 说明 |
| :--- | :--- |
| **任务类型** | 多类别目标检测（工程机械识别） |
| **图像总数** | 2,000+ 张（清晰，无人机俯视视角） |
| **标注格式** | YOLO `.txt`（已标注，可直接使用） |
| **类别数量** | 11 类：<br>• 压路机<br>• 叉车<br>• 吊塔<br>• 塔吊<br>• 大型吊车<br>• 挖掘机<br>• 推土机<br>• 斗臂车<br>• 混凝土搅拌车<br>• 重型运输车辆 |
| **应用场景** | 智慧工地、无人机巡检、施工进度分析、安全监管 |

> ✅ 支持输出为 VOC、COCO、YOLO 等多种格式，适合主流目标检测框架。

---

## 📂 推荐目录结构

```bash
construction_dataset/
│
├── images/
│   ├── train/          # 训练图像
│   ├── val/            # 验证图像
│   └── test/           # 测试图像
│
├── labels/
│   ├── train/          # YOLO .txt 标注文件
│   ├── val/
│   └── test/
│
├── data.yaml           # 配置文件
└── README.md
```

> ✅ 确保 `images` 和 `labels` 文件名一一对应。

---

## 📄 `data.yaml` 配置文件

```yaml
# data.yaml
train: ./construction_dataset/images/train
val: ./construction_dataset/images/val
test: ./construction_dataset/images/test

nc: 11

names: 
  - roller              # 压路机
  - forklift            # 叉车
  - deta                # 吊塔（或根据实际命名调整）
  - tower_crane         # 塔吊
  - large_crane         # 大型吊车
  - excavator           # 挖掘机
  - bulldozer           # 推土机
  - boom_truck          # 斗臂车
  - concrete_mixer      # 混凝土搅拌车
  - heavy_truck         # 重型运输车辆
```

> 💡 建议使用英文命名便于模型训练。若原始标签为中文，请确保映射一致。

---

## 🚀 YOLOv8 训练代码（11类工程机械）

```python
# train_construction.py
from ultralytics import YOLO
import torch
import os

# ==================== 配置参数 ====================
MODEL_TYPE = 'yolov8m.pt'           # 推荐：yolov8m（精度高），yolov8s（轻量）
DATA_CONFIG = 'construction_dataset/data.yaml'
EPOCHS = 100
BATCH_SIZE = 32                     # 根据 GPU 显存调整（16/32）
IMG_SIZE = 640                      # 输入尺寸
PROJECT_NAME = 'construction_vehicle_detection'
EXPERIMENT_NAME = 'yolov8m_640_construction'

os.makedirs(f"runs/train/{EXPERIMENT_NAME}", exist_ok=True)

# ==================== 设备检查 ====================
DEVICE = '0' if torch.cuda.is_available() else 'cpu'
print(f"✅ 使用设备: {DEVICE}")

# ==================== 加载模型 ====================
model = YOLO(MODEL_TYPE)

# ==================== 开始训练 ====================
results = model.train(
    data=DATA_CONFIG,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    imgsz=IMG_SIZE,
    project=PROJECT_NAME,
    name=EXPERIMENT_NAME,
    save=True,
    save_period=10,
    device=DEVICE,
    workers=4,
    optimizer='AdamW',
    lr0=1e-3,
    lrf=1e-2,
    momentum=0.937,
    weight_decay=1e-4,
    warmup_epochs=3.0,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    close_mosaic=10,
    augment=True,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=15.0,           # 无人机图方向多变
    translate=0.3,
    scale=0.7,
    shear=2.0,
    flipud=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.1,         # 提升小目标（如叉车）检出率
    patience=20,            # 早停
)
```

---

## 🔍 模型验证与评估

```python
# validate.py
from ultralytics import YOLO

model = YOLO(f'runs/train/{EXPERIMENT_NAME}/weights/best.pt')
metrics = model.val(
    data=DATA_CONFIG,
    split='val',
    imgsz=IMG_SIZE,
    conf=0.001,
    iou=0.5,
    device=DEVICE,
    save_json=True,
)

print(f"📊 mAP@0.5: {metrics.box.map:.4f}")
print(f"📊 mAP@0.5:0.95: {metrics.box.map50:.4f}")
print(f"📊 Precision: {metrics.box.p:.4f}")
print(f"📊 Recall: {metrics.box.r:.4f}")

# 按类别输出 AP
for i, name in enumerate(metrics.names):
    print(f"  ├─ {name}: AP@0.5 = {metrics.box.ap[i]:.4f}")
```

---

## 🔦 推理代码（支持图片/视频/摄像头）

```python
# predict.py
from ultralytics import YOLO

model = YOLO(f'runs/train/{EXPERIMENT_NAME}/weights/best.pt')

source = 'construction_dataset/images/test'  # 或 'drone_video.mp4', '0'

results = model.predict(
    source=source,
    imgsz=IMG_SIZE,
    conf=0.3,
    iou=0.5,
    device=DEVICE,
    show=True,
    save=True,
    project='runs/predict/construction_result',
    name='result',
    line_width=2,
    verbose=True,
    max_det=300,
)

for r in results:
    boxes = r.boxes
    print(f"📷 图像: {r.path}, 检测到 {len(boxes)} 个机械")
```

---

## 🎯 优化建议（提升性能）

| 技巧 | 说明 |
|------|------|
| **高分辨率训练（1024）** | 若图像清晰，可尝试 `imgsz=1024` 提升小目标检出率 |
| **TTA（Test-Time Augmentation）** | 推理时启用多尺度增强 |
| **Copy-Paste 增强** | 将小型机械（如叉车）粘贴到新背景 |
| **使用 YOLOv8l** | 追求更高精度时使用 |
| **后处理过滤** | 设置最小面积阈值避免误检 |

---

## 📦 模型导出（ONNX / TensorRT）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/train/yolov8m_640_construction/weights/best.pt')

# 导出为 ONNX
model.export(format='onnx', opset=12)

# 导出为 TensorRT（用于 Jetson）
model.export(format='torchscript')
```

---

![ ](https://i-blog.csdnimg.cn/direct/06132778deda4e0899486e4d0552b696.png)

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bb5c8d1f4e274affbb09e51d58eaf46e.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e43a8641da6f463eb9b7aba6a29ea7d7.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a89375538cb84951a0b7b76f8471a144.png)
1
