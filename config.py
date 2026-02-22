# === 跳一跳自动脚本配置（电脑微信版） ===

# 按压时间系数（毫秒/像素）
# 电脑端分辨率不同需微调，建议从 2.0 开始调
PRESS_COEFFICIENT = 3.85

# 截图保存路径
SCREENSHOT_PATH = "screenshot.png"

# 游戏窗口区域 (left, top, width, height)
# 设为 None 则自动全屏截图，建议手动设置为微信窗口区域以提高识别精度
# 例如: GAME_REGION = (100, 200, 400, 700)
# 设为 None 则自动检测微信跳一跳窗口位置
GAME_REGION = None

# 鼠标点击位置（游戏窗口内任意空白处，用于长按跳跃）
# 设为 None 则自动点击游戏区域中央偏下位置
CLICK_POS = None

# 扫描参数（相对于截图区域的比例）
SCAN_START_Y_RATIO = 0.3
SCAN_END_Y_RATIO = 0.65

# 每次跳跃后等待时间（秒）
JUMP_DELAY = 1.5

# 是否保存调试截图
DEBUG = True
