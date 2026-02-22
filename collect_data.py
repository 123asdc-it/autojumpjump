"""
数据收集工具：半自动标注
截图后弹出窗口，依次点击棋子中心和目标中心
自动保存 YOLO 格式标注

用法：python3 collect_data.py
  - 点击棋子中心（第1次点击）
  - 点击目标中心（第2次点击）
  - 自动保存并截下一张
  - z = 撤销上一次点击
  - r = 重置当前所有点击
  - 空格 = 跳过当前截图
  - ESC = 退出
"""
import os
import cv2
import numpy as np
import pyautogui
import time
import sys

sys.path.insert(0, '.')

try:
    import Quartz
    HAS_QUARTZ = True
except ImportError:
    HAS_QUARTZ = False

# 数据保存目录
IMG_DIR = "dataset/images"
LABEL_DIR = "dataset/labels"
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)

clicks = []
current_img = None
original_img = None  # 保存原始截图用于撤销


def detect_game_window():
    if not HAS_QUARTZ:
        return None
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly,
        Quartz.kCGNullWindowID)
    for w in windows:
        owner = w.get('kCGWindowOwnerName', '')
        name = w.get('kCGWindowName', '')
        if '微信' in owner and '跳一跳' in str(name):
            bounds = w.get('kCGWindowBounds', {})
            return (int(bounds['X']), int(bounds['Y']),
                    int(bounds['Width']), int(bounds['Height']))
    return None


def redraw():
    """根据当前 clicks 重新绘制标记"""
    global current_img
    current_img = original_img.copy()
    if len(clicks) >= 1:
        x, y = clicks[0]
        cv2.circle(current_img, (x, y), 8, (0, 0, 255), 2)
        cv2.putText(current_img, "piece", (x+10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if len(clicks) >= 2:
        x, y = clicks[1]
        cv2.circle(current_img, (x, y), 8, (0, 255, 0), 2)
        cv2.putText(current_img, "target", (x+10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.line(current_img, clicks[0], clicks[1], (255, 0, 0), 1)
    cv2.imshow("Label Tool", current_img)


def on_mouse(event, x, y, flags, param):
    global clicks
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicks) >= 2:
            return  # 已经点了两个点，忽略
        clicks.append((x, y))
        redraw()


def save_yolo_label(img_path, img_shape, piece_xy, target_xy):
    """保存 YOLO 目标检测格式标注
    class 0 = piece, class 1 = target
    格式: class x_center y_center width height (归一化)
    """
    h, w = img_shape[:2]
    # 用固定的小框表示关键点位置
    box_w, box_h = 30.0 / w, 30.0 / h

    label_name = os.path.splitext(os.path.basename(img_path))[0] + ".txt"
    label_path = os.path.join(LABEL_DIR, label_name)

    with open(label_path, 'w') as f:
        # piece
        px, py = piece_xy
        f.write(f"0 {px/w:.6f} {py/h:.6f} {box_w:.6f} {box_h:.6f}\n")
        # target
        tx, ty = target_xy
        f.write(f"1 {tx/w:.6f} {ty/h:.6f} {box_w:.6f} {box_h:.6f}\n")


def count_existing():
    return len([f for f in os.listdir(IMG_DIR) if f.endswith('.png')])


def main():
    global clicks, current_img, original_img

    print("=" * 50)
    print("  跳一跳数据收集工具")
    print("  点击顺序：1.棋子中心  2.目标中心")
    print("  z=撤销  r=重置  空格=跳过  ESC=退出")
    print("=" * 50)

    existing = count_existing()
    print(f"[i] 已有 {existing} 张标注数据")

    cv2.namedWindow("Label Tool", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Label Tool", on_mouse)

    idx = existing
    while True:
        # 截图
        input(f"\n[{idx}] 按回车截图（先切到游戏窗口再回来）...")

        region = detect_game_window()
        if region:
            screenshot = pyautogui.screenshot(region=region)
        else:
            print("[!] 未检测到跳一跳窗口，使用全屏")
            screenshot = pyautogui.screenshot()

        img = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        original_img = img.copy()
        current_img = img.copy()
        clicks = []

        cv2.imshow("Label Tool", current_img)
        print("    请在窗口中依次点击：1.棋子中心  2.目标中心")

        # 等待两次点击
        while len(clicks) < 2:
            key = cv2.waitKey(100)
            if key == 27:  # ESC
                print(f"\n[i] 退出，共收集 {idx} 张")
                cv2.destroyAllWindows()
                return
            elif key == 32:  # 空格
                print("    跳过")
                break
            elif key == ord('z'):  # 撤销
                if clicks:
                    removed = clicks.pop()
                    print(f"    撤销 ({removed[0]}, {removed[1]})")
                    redraw()
            elif key == ord('r'):  # 重置
                clicks = []
                print("    已重置")
                redraw()

        if len(clicks) == 2:
            # 保存
            img_name = f"jump_{idx:04d}.png"
            img_path = os.path.join(IMG_DIR, img_name)
            cv2.imwrite(img_path, img)
            save_yolo_label(img_path, img.shape, clicks[0], clicks[1])
            print(f"    已保存 {img_name} + 标注")
            idx += 1

            # 短暂显示结果
            cv2.waitKey(500)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
