# -*- coding:utf-8 -*-
"""
按压系数自动调节器

根据每跳的反馈自动微调 PRESS_COEFFICIENT：
- 跳到中心(2分) → 当前系数最优，记录并强化（3倍权重）
- 正常跳上 → 小幅向中心跳的最优值靠拢
- 跳死 → 根据方向调整（过头减小，不够增大）

按距离分桶，不同跳跃距离可以有不同的最优系数
"""

import numpy as np
import json
import os


class CoefficientTuner:

    def __init__(self, initial_coeff=3.85, log_dir='rl_logs'):
        self.coeff = initial_coeff
        self.initial_coeff = initial_coeff
        self.log_dir = log_dir
        self.config_file = os.path.join(log_dir, 'coefficient.json')

        # 调节参数
        self.lr = 0.003
        self.lr_decay = 0.9999
        self.min_lr = 0.0003
        self.momentum = 0.8
        self.velocity = 0.0

        # 按距离分桶记录最优系数
        self.bin_size = 25  # 每25像素一个桶
        self.distance_bins = {}
        self.optimal_records = []  # 中心跳的系数记录

        os.makedirs(log_dir, exist_ok=True)
        self._load()

    def _load(self):
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    d = json.load(f)
                    self.coeff = d.get('coeff', self.initial_coeff)
                    self.distance_bins = d.get('distance_bins', {})
                    self.optimal_records = d.get('optimal_records', [])
                    self.lr = d.get('lr', self.lr)
                    print(f'[Tuner] 恢复 coeff={self.coeff:.4f}')
            except Exception:
                pass

    def save(self):
        with open(self.config_file, 'w') as f:
            json.dump({
                'coeff': self.coeff,
                'distance_bins': self.distance_bins,
                'optimal_records': self.optimal_records[-500:],
                'lr': self.lr,
            }, f)

    def get_coefficient(self, distance=None):
        """获取当前最优系数，如果有该距离桶的数据则用桶内均值"""
        if distance is not None:
            bk = str(int(distance // self.bin_size) * self.bin_size)
            if bk in self.distance_bins and len(self.distance_bins[bk]) >= 5:
                return float(np.mean(self.distance_bins[bk][-20:]))
        return self.coeff

    def update(self, distance, press_time_ms, is_center, is_dead, overshoot=None):
        """
        根据跳跃结果更新系数

        overshoot: True=跳过头, False=跳不够, None=未知
        """
        actual_coeff = press_time_ms / distance if distance > 0 else self.coeff
        bk = str(int(distance // self.bin_size) * self.bin_size)

        if is_center:
            # 最优！记录3次（3倍权重）
            if bk not in self.distance_bins:
                self.distance_bins[bk] = []
            for _ in range(3):
                self.distance_bins[bk].append(actual_coeff)
            self.distance_bins[bk] = self.distance_bins[bk][-50:]

            self.optimal_records.append({
                'distance': float(distance),
                'coeff': float(actual_coeff),
            })

            # 用更大学习率向最优值靠拢
            delta = actual_coeff - self.coeff
            self.velocity = self.momentum * self.velocity + (1 - self.momentum) * delta
            self.coeff += self.lr * 2.0 * self.velocity
            print(f'  [Tuner] 中心! coeff → {self.coeff:.4f} (optimal={actual_coeff:.4f})')

        elif is_dead:
            if overshoot is True:
                self.velocity = self.momentum * self.velocity - (1 - self.momentum) * 0.5
                self.coeff += self.lr * self.velocity
                print(f'  [Tuner] 过头死, coeff → {self.coeff:.4f}')
            elif overshoot is False:
                self.velocity = self.momentum * self.velocity + (1 - self.momentum) * 0.5
                self.coeff += self.lr * self.velocity
                print(f'  [Tuner] 不够死, coeff → {self.coeff:.4f}')
            else:
                noise = np.random.normal(0, 0.008)
                self.coeff += noise
                print(f'  [Tuner] 未知死因, 探索 coeff → {self.coeff:.4f}')

        else:
            # 正常跳上，记录到桶
            if bk not in self.distance_bins:
                self.distance_bins[bk] = []
            self.distance_bins[bk].append(actual_coeff)
            self.distance_bins[bk] = self.distance_bins[bk][-50:]

            # 如果有该距离的中心跳记录，向其靠拢
            opt = [r['coeff'] for r in self.optimal_records
                   if abs(r['distance'] - distance) < self.bin_size]
            if opt:
                target = np.mean(opt[-10:])
                delta = target - self.coeff
                self.velocity = self.momentum * self.velocity + (1 - self.momentum) * delta
                self.coeff += self.lr * 0.5 * self.velocity

        self.lr = max(self.min_lr, self.lr * self.lr_decay)
        self.coeff = np.clip(self.coeff, 1.5, 8.0)

        if len(self.optimal_records) % 20 == 0:
            self.save()

        return self.coeff

    def get_stats(self):
        return {
            'coeff': self.coeff,
            'lr': self.lr,
            'optimal_count': len(self.optimal_records),
            'bins': len(self.distance_bins),
        }
