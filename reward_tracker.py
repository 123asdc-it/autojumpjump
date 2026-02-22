# -*- coding:utf-8 -*-
"""
奖励追踪器 - 死亡检测、分数变化检测、中心命中判定
针对 macOS 桌面微信跳一跳，基于实际截图校准
"""

import numpy as np
import cv2
import json
import os
import time


class RewardTracker:

    def __init__(self, log_dir='rl_logs'):
        self.log_dir = log_dir
        self.history = []
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, 'reward_log.json')
        self._load_history()

    def _load_history(self):
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, 'r') as f:
                    self.history = json.load(f).get('history', [])
                    print(f'[RewardTracker] 加载历史: {len(self.history)} 跳')
            except Exception:
                pass

    def save_history(self):
        with open(self.log_file, 'w') as f:
            json.dump({'history': self.history[-5000:]}, f, ensure_ascii=False)

    def _get_score_region(self, img):
        """提取分数显示区域（自适应窗口大小）"""
        h, w = img.shape[:2]
        y1, y2 = int(h * 0.10), int(h * 0.20)
        x1, x2 = int(w * 0.30), int(w * 0.70)
        return img[y1:y2, x1:x2]

    def detect_score_change(self, img_before, img_after):
        """
        对比跳跃前后分数区域，判断 +1 还是 +2（中心）
        返回: (score_delta, is_center)
        """
        r_before = self._get_score_region(img_before)
        r_after = self._get_score_region(img_after)

        diff = cv2.absdiff(r_before, r_after)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        change = int(np.sum(diff_gray > 30))

        if change < 20:
            return 0, False

        # 白色像素指纹对比
        g1 = cv2.cvtColor(r_before, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(r_after, cv2.COLOR_BGR2GRAY)
        _, b1 = cv2.threshold(g1, 220, 255, cv2.THRESH_BINARY)
        _, b2 = cv2.threshold(g2, 220, 255, cv2.THRESH_BINARY)
        delta = int(np.sum(b2 > 0)) - int(np.sum(b1 > 0))

        if delta > 100:
            return 2, True
        elif delta > 15:
            return 1, False
        return 0, False

    def detect_game_over(self, img):
        """
        检测游戏结束
        实测：正常游戏中部亮度 ~180+，结束时 ~90
        结束时有"再来一局"大白色按钮在 y_ratio≈0.83
        """
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 方法1: 中部亮度（最可靠）
        mid = gray[int(h * 0.3):int(h * 0.6), :]
        mean_b = float(np.mean(mid))

        # 方法2: 检测"再来一局"按钮（y≈0.78~0.87 的大白色矩形）
        btn_y1 = int(h * 0.78)
        btn_y2 = int(h * 0.87)
        btn_x1 = int(w * 0.20)
        btn_x2 = int(w * 0.80)
        btn_region = gray[btn_y1:btn_y2, btn_x1:btn_x2]
        _, btn_bin = cv2.threshold(btn_region, 220, 255, cv2.THRESH_BINARY)
        white_ratio = np.sum(btn_bin > 0) / btn_bin.size

        is_over = False
        confidence = 0.0

        # 画面变暗 + 有大白色按钮 = 确定死了
        if mean_b < 130 and white_ratio > 0.3:
            is_over = True
            confidence = 0.95
        elif mean_b < 120:
            is_over = True
            confidence = 0.85
        elif white_ratio > 0.4 and mean_b < 150:
            is_over = True
            confidence = 0.75

        return is_over, confidence

    def get_restart_button_pos(self, img):
        """
        返回"再来一局"按钮的中心坐标（相对于截图）
        实测按钮在 y_ratio≈0.83, x居中
        """
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 在按钮区域找最大白色连通域
        btn_y1 = int(h * 0.75)
        btn_y2 = int(h * 0.90)
        region = gray[btn_y1:btn_y2, :]
        _, binary = cv2.threshold(region, 220, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
        best = None
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            # 按钮是宽矩形，面积较大
            if area > 3000 and bw > bh * 2:
                if best is None or area > best[0]:
                    cx, cy = centroids[i]
                    best = (area, int(cx), int(cy) + btn_y1)

        if best:
            return best[1], best[2]
        # 回退：用固定比例
        return w // 2, int(h * 0.83)

    def detect_center_hit_by_animation(self, img):
        """跳到中心时的白色波纹动画检测"""
        h, w = img.shape[:2]
        mid = img[int(h * 0.25):int(h * 0.70), int(w * 0.1):int(w * 0.9)]
        gray = cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY)
        _, bright = cv2.threshold(gray, 248, 255, cv2.THRESH_BINARY)
        white_ratio = np.sum(bright > 0) / bright.size
        return white_ratio > 0.10

    def record_jump(self, step, distance, press_time, coefficient,
                    piece_pos, target_pos,
                    score_delta=0, is_center=False, is_dead=False):
        if is_dead:
            reward, weight = -1.0, 1.0
        elif is_center:
            reward, weight = 2.0, 3.0
        else:
            reward, weight = 1.0, 1.0

        record = {
            'step': int(step), 'ts': time.time(),
            'distance': float(distance),
            'press_time': float(press_time),
            'coefficient': float(coefficient),
            'piece_pos': [float(x) for x in piece_pos],
            'target_pos': [float(x) for x in target_pos],
            'score_delta': int(score_delta),
            'is_center': bool(is_center), 'is_dead': bool(is_dead),
            'reward': float(reward), 'weight': float(weight),
        }
        self.history.append(record)
        if len(self.history) % 50 == 0:
            self.save_history()
        return record

    def get_recent_stats(self, n=50):
        recent = self.history[-n:] if len(self.history) >= n else self.history
        if not recent:
            return {}
        total = len(recent)
        deaths = sum(1 for r in recent if r['is_dead'])
        centers = sum(1 for r in recent if r['is_center'])
        streak = 0
        for r in reversed(self.history):
            if r['is_dead']:
                break
            streak += 1
        return {
            'total': total, 'deaths': deaths,
            'death_rate': deaths / total,
            'centers': centers, 'center_rate': centers / total,
            'avg_reward': float(np.mean([r['reward'] for r in recent])),
            'streak': streak,
        }
