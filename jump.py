"""
微信跳一跳自动脚本（电脑微信版）- YOLO 版
原理：截取电脑屏幕 → YOLO 识别棋子和目标方块 → 计算距离 → 模拟鼠标长按跳跃
"""

import os
import sys
import time
import math

import cv2
import numpy as np
import pyautogui
from PIL import Image
from ultralytics import YOLO

try:
    import Quartz
    HAS_QUARTZ = True
except ImportError:
    HAS_QUARTZ = False

import config

# pyautogui 安全设置
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

# 加载 YOLO 模型
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'best.pt')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(os.path.dirname(__file__), 'yolov8n.pt')
model = YOLO(MODEL_PATH)


def detect_game_window():
    """自动检测微信跳一跳窗口位置"""
    if not HAS_QUARTZ:
        return None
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


def take_screenshot():
    """截取游戏窗口区域"""
    region = config.GAME_REGION or detect_game_window()
    if region:
        screenshot = pyautogui.screenshot(region=region)
    else:
        print("[!] 未检测到跳一跳窗口，使用全屏截图")
        screenshot = pyautogui.screenshot()
    screenshot.save(config.SCREENSHOT_PATH)
    return screenshot, region


def mouse_press(duration_s, click_x, click_y):
    """模拟鼠标长按"""
    pyautogui.moveTo(click_x, click_y)
    pyautogui.mouseDown()
    time.sleep(duration_s)
    pyautogui.mouseUp()


def find_positions(img_array):
    """
    用 YOLO 模型识别棋子和目标位置
    返回 (piece_x, piece_y, target_x, target_y) 或 None
    """
    results = model(img_array, verbose=False)[0]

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

    return piece_pos, target_pos


def save_debug_image(img_array, piece_pos, target_pos, step):
    """保存标注了棋子和目标位置的调试图"""
    debug_img = img_array.copy()
    if piece_pos:
        cv2.circle(debug_img, (piece_pos[0], piece_pos[1]), 12, (0, 0, 255), 2)
        cv2.putText(debug_img, f"piece {piece_pos[2]:.2f}",
                    (piece_pos[0] - 20, piece_pos[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if target_pos:
        cv2.circle(debug_img, (target_pos[0], target_pos[1]), 12, (0, 255, 0), 2)
        cv2.putText(debug_img, f"target {target_pos[2]:.2f}",
                    (target_pos[0] - 20, target_pos[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if piece_pos and target_pos:
        cv2.line(debug_img, (piece_pos[0], piece_pos[1]),
                 (target_pos[0], target_pos[1]), (255, 0, 0), 2)

    os.makedirs("debug", exist_ok=True)
    cv2.imwrite(f"debug/step_{step:04d}.png", debug_img)


def get_click_position(region):
    """获取鼠标点击位置（屏幕绝对坐标）"""
    if config.CLICK_POS:
        return config.CLICK_POS
    if region:
        rx, ry, rw, rh = region
        return (rx + rw // 2, ry + int(rh * 0.75))
    return (500, 500)


def jump_once(step=0):
    """执行一次跳跃"""
    screenshot, region = take_screenshot()
    img_array = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)

    piece_pos, target_pos = find_positions(img_array)

    if piece_pos is None:
        print("[✗] 无法识别棋子位置")
        return False
    if target_pos is None:
        print("[✗] 无法识别目标方块位置")
        return False

    piece_x, piece_y = piece_pos[0], piece_pos[1]
    target_x, target_y = target_pos[0], target_pos[1]

    distance = math.sqrt((target_x - piece_x) ** 2 + (target_y - piece_y) ** 2)
    press_time_ms = distance * config.PRESS_COEFFICIENT
    press_time_s = max(press_time_ms / 1000.0, 0.2)

    print(f"[→] 第 {step + 1} 跳 | "
          f"棋子({piece_x},{piece_y}) → 目标({target_x},{target_y}) | "
          f"距离: {distance:.1f}px | 按压: {press_time_ms:.0f}ms | "
          f"置信度: {piece_pos[2]:.2f}/{target_pos[2]:.2f}")

    if config.DEBUG:
        save_debug_image(img_array, piece_pos, target_pos, step)

    click_x, click_y = get_click_position(region)
    mouse_press(press_time_s, click_x, click_y)

    return True


def main():
    print("=" * 50)
    print("  微信跳一跳自动脚本（YOLO 版）")
    print("  鼠标移到屏幕左上角可紧急停止")
    print("  按 Ctrl+C 停止脚本")
    print("=" * 50)
    print(f"[i] 模型: {MODEL_PATH}")
    print(f"[i] 按压系数: {config.PRESS_COEFFICIENT}")
    print(f"[i] 跳跃间隔: {config.JUMP_DELAY}s")

    if config.GAME_REGION:
        print(f"[i] 游戏区域: {config.GAME_REGION} (手动配置)")
    else:
        region = detect_game_window()
        if region:
            print(f"[i] 游戏区域: {region} (自动检测)")
        else:
            print("[!] 未检测到跳一跳窗口，请先打开微信跳一跳小程序")
            return
    print()

    print("[!] 3 秒后开始，请切换到微信跳一跳窗口...")
    for i in range(3, 0, -1):
        print(f"    {i}...")
        time.sleep(1)
    print("[▶] 开始!")
    print()

    step = 0
    try:
        while True:
            success = jump_once(step)
            if not success:
                print("[!] 识别失败，等待 3 秒后重试...")
                time.sleep(3)
                continue
            step += 1
            time.sleep(config.JUMP_DELAY)
    except KeyboardInterrupt:
        print(f"\n[■] 已停止，共完成 {step} 次跳跃")
    except pyautogui.FailSafeException:
        print(f"\n[■] 检测到鼠标移至左上角，紧急停止！共完成 {step} 次跳跃")


if __name__ == "__main__":
    main()
