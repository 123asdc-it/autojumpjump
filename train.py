"""
训练 YOLOv8 模型识别跳一跳棋子和目标
"""
import os
import shutil
from ultralytics import YOLO

# 使用 YOLOv8n（最小最快的模型，适合小数据集）
model = YOLO('yolov8n.pt')

# 训练
results = model.train(
    data='dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=8,
    name='jump_detect',
    patience=20,       # 早停：20轮没提升就停
    augment=True,      # 数据增强
    mosaic=0.5,        # 马赛克增强（小数据集适当降低）
    mixup=0.1,
    degrees=5,         # 轻微旋转
    scale=0.3,         # 缩放增强
    fliplr=0.5,        # 水平翻转
    flipud=0.0,        # 不做垂直翻转（游戏画面不会倒过来）
)

print("\n训练完成！")
train_best = 'runs/detect/jump_detect/weights/best.pt'
if os.path.exists(train_best):
    shutil.copy2(train_best, 'best.pt')
print(f"最佳模型: best.pt")
