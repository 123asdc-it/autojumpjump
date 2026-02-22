# -*- coding:utf-8 -*-
"""
跳一跳 自动强化学习系统 - 完整版

修复版：
- 分辨率自适应（不依赖固定窗口大小）
- YOLO 检测不到 target 时用传统 CV 兜底
- 死亡检测基于实际截图校准（中部亮度 + 按钮检测）
- "再来一局"按钮通过连通域精确定位后点击
- 棋子检测不到时用 HSV 颜色兜底

用法:
  python run_rl.py
  python run_rl.py --coefficient 3.85 --max-rounds 100 --debug
"""

import os
import sys
import time
import math
import signal
import argparse
import subprocess

import cv2
import numpy as np
import pyautogui
from ultralytics import YOLO

import Quartz
from Quartz import (CGEventCreateMouseEvent, CGEventPost,
                    kCGEventLeftMouseDown, kCGEventLeftMouseUp,
                    kCGHIDEventTap, CGPointMake)

import config
from reward_tracker import RewardTracker
from coefficient_tuner import CoefficientTuner
from auto_trainer import AutoTrainer

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def activate_game_window():
    """激活微信小程序窗口到前台"""
    try:
        subprocess.run(['osascript', '-e',
            'tell application "System Events" to set frontmost of process "微信" to true'],
            capture_output=True, timeout=3)
    except Exception:
        pass


def quartz_click(x, y):
    """用 Quartz 底层 API 点击（pyautogui 对微信窗口无效）"""
    point = CGPointMake(x, y)
    down = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, point, 0)
    up = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, point, 0)
    CGEventPost(kCGHIDEventTap, down)
    time.sleep(0.05)
    CGEventPost(kCGHIDEventTap, up)


def quartz_long_press(x, y, duration):
    """用 Quartz 底层 API 长按（模拟跳跃）"""
    point = CGPointMake(x, y)
    down = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, point, 0)
    up = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, point, 0)
    CGEventPost(kCGHIDEventTap, down)
    time.sleep(duration)
    CGEventPost(kCGHIDEventTap, up)


def detect_game_window():
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
    for w in windows:
        owner = w.get('kCGWindowOwnerName', '')
        name = w.get('kCGWindowName', '')
        if '微信' in owner and '跳一跳' in str(name):
            bounds = w.get('kCGWindowBounds', {})
            x = int(bounds.get('X', 0))
            y = int(bounds.get('Y', 0))
            width = int(bounds.get('Width', 0))
            height = int(bounds.get('Height', 0))
            if width > 0 and height > 0:
                return (x, y, width, height)
    return None


# ============================================================
#  传统 CV 检测（YOLO 兜底）
# ============================================================

def find_piece_by_hsv(img):
    """
    用 HSV 颜色检测棋子（紫色小人）
    实测棋子 HSV: H=115~135, S=80~130, V=70~110
    返回 (cx, cy) 或 None
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([110, 60, 55]), np.array([140, 140, 120]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        # 棋子特征：面积适中，偏瘦长
        if area > 80 and bh > bw and bh > 15:
            if best is None or area > best[0]:
                cx, cy = centroids[i]
                # 棋子底部中心更准确
                ys = np.where(labels == i)[0]
                bottom_y = int(ys.max())
                best = (area, int(cx), bottom_y)

    if best:
        return best[1], best[2]
    return None


def find_target_by_cv(img, piece_pos):
    """
    传统 CV 检测目标方块
    思路：找到棋子上方、与背景色差异最大的色块
    目标方块的顶面通常是纯色，与背景 (247,229,216) 差异明显

    返回 (cx, cy) 或 None
    """
    h, w = img.shape[:2]
    piece_x, piece_y = piece_pos

    # 只搜索棋子上方的区域（目标总在棋子上方）
    search_top = int(h * 0.15)  # 跳过分数区域
    search_bottom = piece_y - 10
    if search_bottom <= search_top:
        return None

    search_region = img[search_top:search_bottom, :, :]
    sr_h, sr_w = search_region.shape[:2]

    # 计算与背景色的差异
    bg_color = np.array([247, 229, 216], dtype=np.float32)
    diff = np.sqrt(np.sum((search_region.astype(np.float32) - bg_color) ** 2, axis=2))

    # 阈值化：差异大于40的认为是非背景
    non_bg = (diff > 40).astype(np.uint8) * 255

    # 去掉棋子区域（棋子可能延伸到搜索区域底部）
    piece_rel_y = piece_y - search_top
    piece_mask_top = max(0, piece_rel_y - 80)
    piece_mask_left = max(0, piece_x - 30)
    piece_mask_right = min(sr_w, piece_x + 30)
    if piece_mask_top < sr_h:
        non_bg[piece_mask_top:, piece_mask_left:piece_mask_right] = 0

    # 去掉太亮的区域（白色方块的阴影等）
    gray = cv2.cvtColor(search_region, cv2.COLOR_BGR2GRAY)
    too_bright = gray > 252
    non_bg[too_bright] = 0

    # 形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    non_bg = cv2.morphologyEx(non_bg, cv2.MORPH_OPEN, kernel)
    non_bg = cv2.morphologyEx(non_bg, cv2.MORPH_CLOSE, kernel)

    # 连通域分析
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(non_bg)

    candidates = []
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 100:
            continue
        cx, cy = centroids[i]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        top_y = stats[i, cv2.CC_STAT_TOP]

        # 排除分数文字（太靠上、太小）
        if cy < sr_h * 0.1 and area < 500:
            continue

        # 排除与棋子重叠的区域
        if abs(cx - piece_x) < 25 and abs(cy + search_top - piece_y) < 60:
            continue

        # 目标方块特征：面积较大，位置在搜索区域中部
        candidates.append({
            'area': area, 'cx': int(cx), 'cy': int(cy) + search_top,
            'top_y': top_y + search_top,
            'w': bw, 'h': bh,
        })

    if not candidates:
        return None

    # 选最大的非棋子色块作为目标
    candidates.sort(key=lambda c: c['area'], reverse=True)
    best = candidates[0]

    # 目标点应该是方块顶面的中心
    # 顶面中心 ≈ (cx, top_y + 方块高度的1/3)
    target_y = best['top_y'] + best['h'] // 3
    return best['cx'], target_y


# ============================================================
#  主玩家
# ============================================================

class RLPlayer:

    def __init__(self, coefficient=3.85, log_dir='rl_logs',
                 retrain_threshold=200, debug=False):
        model_path = os.path.join(PROJECT_DIR, 'best.pt')
        if not os.path.exists(model_path):
            model_path = os.path.join(PROJECT_DIR, 'yolov8n.pt')
        self.model = YOLO(model_path)
        self.model_load_time = time.time()

        self.tracker = RewardTracker(log_dir=log_dir)
        self.tuner = CoefficientTuner(initial_coeff=coefficient, log_dir=log_dir)
        self.trainer = AutoTrainer(
            project_dir=PROJECT_DIR, retrain_threshold=retrain_threshold,
            center_duplicate=3)

        self.debug = debug
        self.step = 0
        self.game_round = 1
        self.round_steps = 0
        self.total_score = 0
        self.region = None
        self.consecutive_failures = 0

        if debug:
            os.makedirs('debug_rl', exist_ok=True)

        print(f'\n{"=" * 55}')
        print(f'  跳一跳 自动强化学习系统')
        print(f'  初始系数: {coefficient}')
        print(f'  重训阈值: {retrain_threshold} 张')
        print(f'  调试模式: {"开" if debug else "关"}')
        print(f'{"=" * 55}\n')

    def _take_screenshot(self):
        """截取游戏窗口（每次重新检测窗口位置，适应窗口移动/缩放）"""
        self.region = config.GAME_REGION or detect_game_window()
        if self.region:
            screenshot = pyautogui.screenshot(region=self.region)
        else:
            screenshot = pyautogui.screenshot()
        img = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        return img

    def _find_positions(self, img):
        """
        检测棋子和目标位置
        优先用 YOLO，检测不到时用传统 CV 兜底
        返回 (piece_pos, target_pos)，格式 (cx, cy, conf) 或 None
        """
        results = self.model(img, verbose=False)[0]
        piece_pos = None
        target_pos = None

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            if cls == 0 and (piece_pos is None or conf > piece_pos[2]):
                piece_pos = (cx, cy, conf)
            elif cls == 1 and (target_pos is None or conf > target_pos[2]):
                target_pos = (cx, cy, conf)

        # 兜底：HSV 找棋子
        if piece_pos is None:
            hsv_result = find_piece_by_hsv(img)
            if hsv_result:
                piece_pos = (hsv_result[0], hsv_result[1], 0.0)
                print(f'  [HSV兜底] 棋子=({hsv_result[0]},{hsv_result[1]})')

        # 兜底：传统 CV 找目标
        if target_pos is None and piece_pos is not None:
            cv_result = find_target_by_cv(img, (piece_pos[0], piece_pos[1]))
            if cv_result:
                target_pos = (cv_result[0], cv_result[1], 0.0)
                print(f'  [CV兜底] 目标=({cv_result[0]},{cv_result[1]})')

        return piece_pos, target_pos

    def _get_click_pos(self):
        """获取鼠标点击位置（屏幕绝对坐标，在游戏窗口内）"""
        if config.CLICK_POS:
            return config.CLICK_POS
        if self.region:
            rx, ry, rw, rh = self.region
            return (rx + rw // 2, ry + int(rh * 0.75))
        return (500, 500)

    def _mouse_press(self, duration_s, click_x, click_y):
        activate_game_window()
        time.sleep(0.1)
        quartz_long_press(click_x, click_y, duration_s)

    def _click_restart(self):
        """精确点击"再来一局"按钮"""
        img = self._take_screenshot()
        btn_x, btn_y = self.tracker.get_restart_button_pos(img)

        # 转换为屏幕绝对坐标
        if self.region:
            rx, ry, rw, rh = self.region
            abs_x = rx + btn_x
            abs_y = ry + btn_y
        else:
            abs_x, abs_y = btn_x, btn_y

        print(f'  [重开] 点击按钮 ({abs_x}, {abs_y})')
        activate_game_window()
        time.sleep(0.2)
        quartz_click(abs_x, abs_y)

    def _reload_model(self):
        model_path = os.path.join(PROJECT_DIR, 'best.pt')
        if not os.path.exists(model_path):
            return
        model_mtime = os.path.getmtime(model_path)
        if model_mtime > self.model_load_time:
            print('[RL] 检测到新模型，重新加载...')
            self.model = YOLO(model_path)
            self.model_load_time = time.time()
            print('[RL] 模型已更新')

    def _save_debug(self, img, piece_pos, target_pos, tag=''):
        if not self.debug:
            return
        vis = img.copy()
        h, w = vis.shape[:2]
        if piece_pos:
            cv2.circle(vis, (piece_pos[0], piece_pos[1]), 8, (0, 0, 255), 2)
            label = f'P {piece_pos[2]:.2f}' if piece_pos[2] > 0 else 'P hsv'
            cv2.putText(vis, label, (piece_pos[0]+10, piece_pos[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        if target_pos:
            color = (0, 255, 255) if 'center' in tag else (0, 255, 0)
            cv2.circle(vis, (target_pos[0], target_pos[1]), 8, color, 2)
            label = f'T {target_pos[2]:.2f}' if target_pos[2] > 0 else 'T cv'
            cv2.putText(vis, label, (target_pos[0]+10, target_pos[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        if piece_pos and target_pos:
            cv2.line(vis, (piece_pos[0], piece_pos[1]),
                     (target_pos[0], target_pos[1]), (255, 0, 0), 1)
        cv2.imwrite(f'debug_rl/step_{self.step:05d}_{tag}.png', vis)

    def play_one_step(self):
        # 1. 截图 + 检测
        img_before = self._take_screenshot()

        # 先检查是不是已经死了（上一跳可能没检测到）
        is_dead, dead_conf = self.tracker.detect_game_over(img_before)
        if is_dead:
            print(f'[!] Step {self.step}: 检测到游戏结束画面 (conf={dead_conf:.2f})')
            return 'dead'

        piece_pos, target_pos = self._find_positions(img_before)

        if piece_pos is None:
            print(f'[✗] Step {self.step}: 无法识别棋子（YOLO+HSV均失败）')
            self.consecutive_failures += 1
            self._save_debug(img_before, None, None, 'fail_piece')
            return 'no_piece'

        if target_pos is None:
            print(f'[✗] Step {self.step}: 无法识别目标（YOLO+CV均失败）')
            self.consecutive_failures += 1
            self._save_debug(img_before, piece_pos, None, 'fail_target')
            return 'no_target'

        self.consecutive_failures = 0

        # 2. 计算距离 + 获取最优系数
        px, py = piece_pos[0], piece_pos[1]
        tx, ty = target_pos[0], target_pos[1]
        distance = math.sqrt((tx - px) ** 2 + (ty - py) ** 2)

        # 安全检查：距离太小或太大说明检测有误
        if distance < 20:
            print(f'[!] Step {self.step}: 距离太小 ({distance:.0f}px)，跳过')
            self._save_debug(img_before, piece_pos, target_pos, 'skip_close')
            return 'skip'
        if distance > 600:
            print(f'[!] Step {self.step}: 距离太大 ({distance:.0f}px)，跳过')
            self._save_debug(img_before, piece_pos, target_pos, 'skip_far')
            return 'skip'

        coeff = self.tuner.get_coefficient(distance)
        press_time_ms = distance * coeff
        press_time_s = max(press_time_ms / 1000.0, 0.15)

        src = 'Y' if piece_pos[2] > 0 else 'H'
        dst = 'Y' if target_pos[2] > 0 else 'C'
        print(f'[→] Step {self.step:04d} | '
              f'棋({px},{py})[{src}] → 标({tx},{ty})[{dst}] | '
              f'距={distance:.0f} 按={press_time_ms:.0f}ms 系数={coeff:.3f}', end='')

        # 3. 跳
        click_x, click_y = self._get_click_pos()
        self._mouse_press(press_time_s, click_x, click_y)

        # 4. 等待落地
        time.sleep(1.5)

        # 5. 跳跃后截图
        img_after = self._take_screenshot()

        # 6. 检测死亡
        is_dead, dead_conf = self.tracker.detect_game_over(img_after)

        # 7. 检测得分
        score_delta = 0
        is_center = False
        if not is_dead:
            score_delta, is_center = self.tracker.detect_score_change(
                img_before, img_after)
            if not is_center:
                time.sleep(0.3)
                img_anim = self._take_screenshot()
                is_center = self.tracker.detect_center_hit_by_animation(img_anim)
                if is_center:
                    score_delta = 2

        # 8. 记录
        self.tracker.record_jump(
            step=self.step, distance=distance,
            press_time=press_time_ms, coefficient=coeff,
            piece_pos=(px, py), target_pos=(tx, ty),
            score_delta=score_delta, is_center=is_center, is_dead=is_dead)

        # 9. 更新系数
        self.tuner.update(
            distance=distance, press_time_ms=press_time_ms,
            is_center=is_center, is_dead=is_dead, overshoot=None)

        # 10. 收集训练数据
        if not is_dead:
            self.trainer.collect(
                img=img_before, piece_pos=(px, py), target_pos=(tx, ty),
                piece_conf=piece_pos[2], target_conf=target_pos[2],
                step=self.step, is_center=is_center)

        # 11. 输出
        if is_center:
            self.total_score += 2
            print(f' | ★★ 中心! +2 (≈{self.total_score}分)')
        elif not is_dead:
            self.total_score += 1
            print(f' | +1 (≈{self.total_score}分)')
        if is_dead:
            print(f' | ✗ 死亡 (conf={dead_conf:.2f})')

        # 12. 调试图
        tag = 'center' if is_center else ('dead' if is_dead else 'ok')
        self._save_debug(img_before, piece_pos, target_pos, tag)

        self.step += 1
        self.round_steps += 1

        if is_dead:
            return 'dead'
        return 'center' if is_center else 'ok'

    def restart_game(self):
        print(f'\n  [第 {self.game_round} 局结束] {self.round_steps} 步, ≈{self.total_score} 分')
        time.sleep(1.0)

        # 多次尝试点击重开按钮
        for attempt in range(3):
            self._click_restart()
            time.sleep(3.0)  # 等久一点让游戏加载

            # 验证是否成功重开
            img = self._take_screenshot()
            is_dead, _ = self.tracker.detect_game_over(img)
            if not is_dead:
                break
            print(f'  [重开] 第 {attempt+1} 次尝试...')
            time.sleep(1.0)

        # 游戏刚开始需要点一下屏幕开始第一跳的准备
        # 等待开场动画完成
        time.sleep(2.0)

        self.game_round += 1
        self.round_steps = 0
        self.total_score = 0
        self.consecutive_failures = 0
        print(f'  [第 {self.game_round} 局开始]\n')

    def print_stats(self):
        stats = self.tracker.get_recent_stats(50)
        ts = self.tuner.get_stats()
        tr = self.trainer.get_stats()
        print(f'\n{"─" * 55}')
        print(f'  局={self.game_round} 总步={self.step}')
        if stats:
            print(f'  近50跳: 死亡率={stats["death_rate"]:.1%} '
                  f'中心率={stats["center_rate"]:.1%} '
                  f'奖励={stats["avg_reward"]:.2f} '
                  f'连续={stats["streak"]}')
        print(f'  系数={ts["coeff"]:.4f} lr={ts["lr"]:.6f} '
              f'最优记录={ts["optimal_count"]}')
        print(f'  数据: 收集={tr["total_collected"]} '
              f'待训={tr["new_data_count"]} '
              f'训练中={"是" if tr["is_training"] else "否"}')
        print(f'{"─" * 55}\n')

    def run(self, max_rounds=None, max_steps=None):
        # 启动前检测窗口
        region = detect_game_window()
        if region:
            print(f'[i] 游戏窗口: {region}')
        else:
            print('[!] 未检测到跳一跳窗口')

        print(f'  [第 {self.game_round} 局开始]\n')

        try:
            while True:
                if max_rounds and self.game_round > max_rounds:
                    print(f'达到最大局数 {max_rounds}')
                    break
                if max_steps and self.step >= max_steps:
                    print(f'达到最大步数 {max_steps}')
                    break

                result = self.play_one_step()

                if result in ('no_piece', 'no_target', 'skip'):
                    if self.consecutive_failures >= 3:
                        print('[!] 连续识别失败，判定为游戏结束')
                        self.print_stats()
                        break
                    else:
                        time.sleep(1.5)
                    continue

                if result == 'dead':
                    self.print_stats()
                    # 死亡后训练本轮新数据
                    if self.trainer.new_data_count > 0:
                        print(f'\n🔄 本轮结束，开始训练 (新数据: {self.trainer.new_data_count} 张)')
                        self.trainer.retrain(background=False)
                        self._reload_model()
                    break
                else:
                    wait = 0.3 + np.random.random() * 0.4
                    time.sleep(wait)

                if self.step % 50 == 0 and self.step > 0:
                    self.print_stats()

        except KeyboardInterrupt:
            print('\n\n⏹ 用户中断，正在安全保存...')
        except pyautogui.FailSafeException:
            print('\n\n⏹ 鼠标移至左上角，紧急停止，正在安全保存...')
        except Exception as e:
            print(f'\n\n⏹ 异常退出: {e}，正在安全保存...')
        finally:
            print('\n💾 保存中...')
            try:
                self.tracker.save_history()
                print('  ✓ 跳跃记录已保存')
            except Exception as e:
                print(f'  ✗ 跳跃记录保存失败: {e}')
            try:
                self.tuner.save()
                print('  ✓ 系数调参已保存')
            except Exception as e:
                print(f'  ✗ 系数调参保存失败: {e}')
            try:
                self.trainer._save_stats()
                print('  ✓ 训练统计已保存')
            except Exception as e:
                print(f'  ✗ 训练统计保存失败: {e}')
            if self.trainer.is_training:
                print('  ⚠ 后台训练仍在进行中，模型训练完成后会自动保存')
            print('\n✅ 安全退出完成')
            self.print_stats()


def main():
    parser = argparse.ArgumentParser(description='跳一跳 自动强化学习')
    parser.add_argument('--coefficient', default=3.85, type=float,
                        help='初始按压系数 (默认 3.85)')
    parser.add_argument('--log-dir', default='rl_logs', help='日志目录')
    parser.add_argument('--retrain-threshold', default=200, type=int,
                        help='触发重训的新数据量 (默认 200)')
    parser.add_argument('--max-rounds', default=None, type=int, help='最大局数')
    parser.add_argument('--max-steps', default=None, type=int, help='最大步数')
    parser.add_argument('--debug', action='store_true', help='保存调试截图')
    args = parser.parse_args()

    player = RLPlayer(
        coefficient=args.coefficient,
        log_dir=args.log_dir,
        retrain_threshold=args.retrain_threshold,
        debug=args.debug,
    )

    print('[!] 3 秒后开始，请确保微信跳一跳窗口可见...')
    for i in range(3, 0, -1):
        print(f'    {i}...')
        time.sleep(1)
    print('[▶] 开始!\n')

    player.run(max_rounds=args.max_rounds, max_steps=args.max_steps)


if __name__ == '__main__':
    main()
