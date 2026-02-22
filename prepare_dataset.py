"""
准备 YOLOv8 训练数据集并开始训练
"""
import os
import shutil
import random

# 路径
BASE = "dataset"
IMG_DIR = os.path.join(BASE, "images")
LABEL_DIR = os.path.join(BASE, "labels")

# 创建 train/val 分割
TRAIN_IMG = os.path.join(BASE, "train/images")
TRAIN_LABEL = os.path.join(BASE, "train/labels")
VAL_IMG = os.path.join(BASE, "val/images")
VAL_LABEL = os.path.join(BASE, "val/labels")

for d in [TRAIN_IMG, TRAIN_LABEL, VAL_IMG, VAL_LABEL]:
    os.makedirs(d, exist_ok=True)

# 收集所有有效数据对
pairs = []
for f in sorted(os.listdir(LABEL_DIR)):
    if not f.endswith('.txt'):
        continue
    img_name = f.replace('.txt', '.png')
    if os.path.exists(os.path.join(IMG_DIR, img_name)):
        pairs.append((img_name, f))

print(f"共 {len(pairs)} 组数据")

# 随机分割 85% train, 15% val
random.seed(42)
random.shuffle(pairs)
split = int(len(pairs) * 0.85)
train_pairs = pairs[:split]
val_pairs = pairs[split:]

print(f"训练集: {len(train_pairs)}, 验证集: {len(val_pairs)}")

# 复制文件
for img_name, label_name in train_pairs:
    shutil.copy2(os.path.join(IMG_DIR, img_name), os.path.join(TRAIN_IMG, img_name))
    shutil.copy2(os.path.join(LABEL_DIR, label_name), os.path.join(TRAIN_LABEL, label_name))

for img_name, label_name in val_pairs:
    shutil.copy2(os.path.join(IMG_DIR, img_name), os.path.join(VAL_IMG, img_name))
    shutil.copy2(os.path.join(LABEL_DIR, label_name), os.path.join(VAL_LABEL, label_name))

print("数据集分割完成")
