# -*- coding:utf-8 -*-
"""
自动数据收集器 - 用传统 CV 自动标注 + 人工确认

流程：
1. 截图
2. 用 HSV 找棋子 + CV 找目标，自动标注
3. 显示标注结果，按 y 确认 / n 跳过 / q 退出
4. 确认后自动保存 YOLO 格式标注

这样比纯手动标注快很多，只需要确认对不对
"""

import os
import sys
import cv2
import numpy as np
import pyautogui
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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


def detect_game_window():
    if not HAS_QUARTZ:
        return None
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
    for w in windows:
        owner = w.get('kCGWindowOwnerName', '')
        name = w.get('kCGWindowName', '')
        if '微信' in owner and '跳一跳' in str(name):
            bounds = w.get('kCGWindowBounds', {})
            return (int(bounds['X']), int(bounds['Y']),
                    int(bounds['Width']), int(bounds['Height']))
    return None


def find_piece_hsv(img):
    """HSV 检测棋子"""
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
        if area > 80 and bh > bw and bh > 15:
            if best is None or area > best[0]:
                cx, cy = centroids[i]
                best = (area, int(cx), int(cy))
    return (best[1], best[2]) if best else None


def find_target_cv(img, piece_pos):
    """传统 CV 检测目标"""
    h, w = img.shape[:2]
    px, py = piece_pos

    search_top = int(h * 0.15)
    search_bottom = py - 10
    if search_bottom <= search_top:
        return None

    region = img[search_top:search_bottom, :, :]
    bg = np.array([247, 229, 216], dtype=np.float32)
    diff = np.sqrt(np.sum((region.astype(np.float32) - bg) ** 2, axis=2))
    non_bg = (diff > 40).astype(np.uint8) * 255

    # 去棋子
    rel_y = py - search_top
    mask_top = max(0, rel_y - 80)
    mask_l = max(0, px - 30)
    mask_r = min(w, px + 30)
    if mask_top < non_bg.shape[0]:
        non_bg[mask_top:, mask_l:mask_r] = 0

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    non_bg[gray > 252] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    non_bg = cv2.morphologyEx(non_bg, cv2.MORPH_OPEN, kernel)
    non_bg = cv2.morphologyEx(non_bg, cv2.MORPH_CLOSE, kernel)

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
        if cy < non_bg.shape[0] * 0.1 and area < 500:
            continue
        if abs(cx - px) < 25 and abs(cy + search_top - py) < 60:
            continue
        candidates.append({
            'area': area, 'cx': int(cx),
            'cy': int(cy) + search_top,
            'top_y': top_y + search_top,
            'h': bh,
        })

    if not candidates:
        return None
    candidates.sort(key=lambda c: c['area'], reverse=True)
    best = candidates[0]
    return best['cx'], best['top_y'] + best['h'] // 3


# 手动修正用的全局变量
manual_clicks = []
manual_mode = False


def on_mouse(event, x, y, flags, param):
    global manual_clicks
    if event == cv2.EVENT_LBUTTONDOWN and manual_mode:
        manual_clicks.append((x, y))
        print(f'    点击: ({x}, {y}) [{len(manual_clicks)}/2]')


def count_existing():
    return len([f for f in os.listdir(IMG_DIR) if f.endswith('.png')])


def main():
    global manual_clicks, manual_mode

    print("=" * 50)
    print("  跳一跳 自动数据收集（新分辨率）")
    print("  自动检测 + 人工确认")
    print("  y=确认  n=跳过  m=手动标注  q=退出")
    print("=" * 50)

    existing = count_existing()
    print(f"[i] 已有 {existing} 张标注数据")

    cv2.namedWindow("Auto Label", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Auto Label", on_mouse)

    idx = existing
    while True:
        input(f"\n[{idx}] 按回车截图...")

        region = detect_game_window()
        if region:
            screenshot = pyautogui.screenshot(region=region)
            print(f"  窗口: {region}")
        else:
            print("[!] 未检测到窗口，全屏截图")
            screenshot = pyautogui.screenshot()

        img = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        print(f"  尺寸: {w}x{h}")

        # 自动检测
        piece = find_piece_hsv(img)
        target = find_target_cv(img, piece) if piece else None

        # 显示结果
        vis = img.copy()
        auto_ok = piece is not None and target is not None

        if piece:
            cv2.circle(vis, piece, 8, (0, 0, 255), 2)
            cv2.putText(vis, "piece", (piece[0]+10, piece[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        if target:
            cv2.circle(vis, target, 8, (0, 255, 0), 2)
            cv2.putText(vis, "target", (target[0]+10, target[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if piece and target:
            cv2.line(vis, piece, target, (255, 0, 0), 1)

        status = "自动检测OK" if auto_ok else "需要手动标注"
        cv2.putText(vis, status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.imshow("Auto Label", vis)

        if auto_ok:
            print(f"  自动: 棋子={piece} 目标={target}")
            print(f"  y=确认 n=跳过 m=手动修正 q=退出")
        else:
            print(f"  自动检测失败，m=手动标注 n=跳过 q=退出")

        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('y') and auto_ok:
                # 保存
                save_data(img, piece, target, idx)
                idx += 1
                break
            elif key == ord('n'):
                print("  跳过")
                break
            elif key == ord('m'):
                # 手动模式
                manual_clicks = []
                manual_mode = True
                print("  手动模式：请依次点击 1.棋子中心 2.目标中心")
                vis2 = img.copy()
                cv2.imshow("Auto Label", vis2)
                while len(manual_clicks) < 2:
                    k = cv2.waitKey(100)
                    if k == 27:  # ESC
                        break
                    # 实时显示点击
                    vis2 = img.copy()
                    for ci, c in enumerate(manual_clicks):
                        color = (0, 0, 255) if ci == 0 else (0, 255, 0)
                        label = "piece" if ci == 0 else "target"
                        cv2.circle(vis2, c, 8, color, 2)
                        cv2.putText(vis2, label, (c[0]+10, c[1]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    cv2.imshow("Auto Label", vis2)

                manual_mode = False
                if len(manual_clicks) == 2:
                    save_data(img, manual_clicks[0], manual_clicks[1], idx)
                    idx += 1
                else:
                    print("  取消手动标注")
                break
            elif key == ord('q'):
                print(f"\n[i] 退出，共 {idx} 张")
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()


def save_data(img, piece_xy, target_xy, idx):
    h, w = img.shape[:2]
    box_w, box_h = 30.0 / w, 30.0 / h

    img_name = f"jump_{idx:04d}.png"
    img_path = os.path.join(IMG_DIR, img_name)
    label_path = os.path.join(LABEL_DIR, f"jump_{idx:04d}.txt")

    cv2.imwrite(img_path, img)
    with open(label_path, 'w') as f:
        px, py = piece_xy
        tx, ty = target_xy
        f.write(f"0 {px/w:.6f} {py/h:.6f} {box_w:.6f} {box_h:.6f}\n")
        f.write(f"1 {tx/w:.6f} {ty/h:.6f} {box_w:.6f} {box_h:.6f}\n")

    print(f"  ✓ 保存 {img_name}")


if __name__ == "__main__":
    main()
