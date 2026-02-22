# -*- coding:utf-8 -*-
"""
自动训练器 - 自动收集 YOLO 训练数据 + 定期重训模型

数据收集：
- 每次成功跳跃后，保存截图 + YOLO 格式标注
- 中心跳的数据复制多份（等效高权重采样）+ 轻微数据增强

重训触发：
- 新数据累积超过阈值后自动触发
- 在原有 best.pt 基础上 fine-tune
"""

import numpy as np
import os
import cv2
import json
import time
import shutil
import threading


class AutoTrainer:

    def __init__(self, project_dir='.', retrain_threshold=100, center_duplicate=3):
        self.project_dir = project_dir
        self.retrain_threshold = retrain_threshold
        self.center_duplicate = center_duplicate
        self.is_training = False

        # 自动收集的数据目录（与原始 dataset 分开）
        self.auto_img_dir = os.path.join(project_dir, 'dataset_auto', 'images')
        self.auto_label_dir = os.path.join(project_dir, 'dataset_auto', 'labels')
        os.makedirs(self.auto_img_dir, exist_ok=True)
        os.makedirs(self.auto_label_dir, exist_ok=True)

        # 原始模型路径
        self.model_path = os.path.join(project_dir, 'best.pt')

        self.new_data_count = 0
        self.total_collected = 0
        self.stats_file = os.path.join(project_dir, 'dataset_auto', 'stats.json')
        self._load_stats()

    def _load_stats(self):
        if os.path.exists(self.stats_file):
            try:
                with open(self.stats_file, 'r') as f:
                    d = json.load(f)
                    self.total_collected = d.get('total_collected', 0)
                    self.new_data_count = d.get('new_data_count', 0)
                    print(f'[Trainer] 已收集 {self.total_collected} 张, '
                          f'待训练 {self.new_data_count} 张')
            except Exception:
                pass

    def _save_stats(self):
        with open(self.stats_file, 'w') as f:
            json.dump({
                'total_collected': self.total_collected,
                'new_data_count': self.new_data_count,
                'last_update': time.time(),
            }, f)

    def collect(self, img, piece_pos, target_pos, piece_conf, target_conf,
                step, is_center=False, is_dead=False):
        """
        收集一跳的 YOLO 训练数据

        参数:
            img: BGR numpy array (截图)
            piece_pos: (cx, cy) 棋子中心
            target_pos: (cx, cy) 目标中心
            piece_conf: 棋子检测置信度
            target_conf: 目标检测置信度
            step: 步数
            is_center: 是否中心跳
            is_dead: 是否死亡（死亡数据不收集）
        """
        if is_dead:
            return 0

        h, w = img.shape[:2]
        ts = int(time.time() * 1000)
        box_w, box_h = 30.0 / w, 30.0 / h  # 与 collect_data.py 一致

        def _save_one(suffix=''):
            name = f'auto_{ts}_{step:05d}{suffix}'
            img_path = os.path.join(self.auto_img_dir, f'{name}.png')
            label_path = os.path.join(self.auto_label_dir, f'{name}.txt')

            save_img = img if not suffix else self._augment(img)
            cv2.imwrite(img_path, save_img)

            with open(label_path, 'w') as f:
                px, py = piece_pos
                tx, ty = target_pos
                f.write(f'0 {px/w:.6f} {py/h:.6f} {box_w:.6f} {box_h:.6f}\n')
                f.write(f'1 {tx/w:.6f} {ty/h:.6f} {box_w:.6f} {box_h:.6f}\n')

        # 保存原始数据
        _save_one()
        copies = 1

        # 中心跳 → 复制多份
        if is_center:
            for i in range(1, self.center_duplicate):
                _save_one(suffix=f'_center{i}')
                copies += 1

        self.new_data_count += copies
        self.total_collected += copies

        if self.total_collected % 10 == 0:
            self._save_stats()

        tag = f'中心x{copies}' if is_center else '普通'
        print(f'  [Trainer] +{copies} ({tag}) 总={self.total_collected} 待训={self.new_data_count}')
        return copies

    def _augment(self, img):
        """轻微数据增强"""
        alpha = np.random.uniform(0.9, 1.1)
        beta = np.random.randint(-10, 10)
        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    def should_retrain(self):
        return self.new_data_count >= self.retrain_threshold and not self.is_training

    def retrain(self, background=True):
        if self.is_training:
            print('[Trainer] 训练进行中，跳过')
            return
        if background:
            t = threading.Thread(target=self._retrain_worker, daemon=True)
            t.start()
            print('[Trainer] 后台训练已启动')
        else:
            self._retrain_worker()

    def _retrain_worker(self):
        self.is_training = True
        print(f'\n{"=" * 50}')
        print(f'[Trainer] 开始重训 YOLO 模型 (新数据: {self.new_data_count})')
        print(f'{"=" * 50}')

        try:
            # 直接用自动收集的数据训练（不合并旧数据）
            train_dir = os.path.join(self.project_dir, 'dataset_auto')

            # 生成 dataset.yaml
            yaml_path = os.path.join(self.project_dir, 'dataset_auto.yaml')
            with open(yaml_path, 'w') as f:
                f.write(f'path: {train_dir}\n')
                f.write('train: images\n')
                f.write('val: images\n')
                f.write('\nnames:\n  0: piece\n  1: target\n')

            # 3. Fine-tune
            from ultralytics import YOLO
            base_model = self.model_path if os.path.exists(self.model_path) else 'yolov8n.pt'
            model = YOLO(base_model)
            model.train(
                data=yaml_path,
                epochs=5,  # fine-tune 不需要太多轮
                imgsz=640,
                batch=8,
                name='jump_retrain',
                patience=10,
                augment=True,
                mosaic=0.5,
                mixup=0.1,
                degrees=5,
                scale=0.3,
                fliplr=0.5,
                flipud=0.0,
                exist_ok=True,
            )

            # 4. 复制新模型到原位置
            new_best = os.path.join(
                self.project_dir, 'runs', 'detect', 'jump_retrain', 'weights', 'best.pt')
            if os.path.exists(new_best):
                # 备份旧模型
                if os.path.exists(self.model_path):
                    backup = self.model_path + f'.bak_{int(time.time())}'
                    shutil.copy2(self.model_path, backup)
                shutil.copy2(new_best, self.model_path)
                print('[Trainer] 新模型已替换 best.pt')

            self.new_data_count = 0
            self._save_stats()
            print('[Trainer] 重训完成!')

        except Exception as e:
            print(f'[Trainer] 重训失败: {e}')
            import traceback
            traceback.print_exc()
        finally:
            self.is_training = False

    def _merge_datasets(self, output_dir):
        """合并原始标注数据 + 自动收集的数据"""
        img_out = os.path.join(output_dir, 'images')
        label_out = os.path.join(output_dir, 'labels')
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(label_out, exist_ok=True)

        # 复制原始训练数据
        orig_img = os.path.join(self.project_dir, 'dataset', 'images')
        orig_label = os.path.join(self.project_dir, 'dataset', 'labels')
        count = 0
        if os.path.isdir(orig_img) and os.path.isdir(orig_label):
            for f in os.listdir(orig_label):
                if not f.endswith('.txt'):
                    continue
                img_name = f.replace('.txt', '.png')
                if os.path.exists(os.path.join(orig_img, img_name)):
                    shutil.copy2(os.path.join(orig_img, img_name),
                                 os.path.join(img_out, img_name))
                    shutil.copy2(os.path.join(orig_label, f),
                                 os.path.join(label_out, f))
                    count += 1

        # 复制自动收集的数据
        auto_count = 0
        for f in os.listdir(self.auto_label_dir):
            if not f.endswith('.txt'):
                continue
            img_name = f.replace('.txt', '.png')
            if os.path.exists(os.path.join(self.auto_img_dir, img_name)):
                shutil.copy2(os.path.join(self.auto_img_dir, img_name),
                             os.path.join(img_out, img_name))
                shutil.copy2(os.path.join(self.auto_label_dir, f),
                             os.path.join(label_out, f))
                auto_count += 1

        print(f'  [Trainer] 合并数据: 原始={count} + 自动={auto_count} = {count + auto_count}')

    def get_stats(self):
        return {
            'total_collected': self.total_collected,
            'new_data_count': self.new_data_count,
            'is_training': self.is_training,
        }
