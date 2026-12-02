# -*- coding: utf-8 -*-
"""config.py —— 第一层:基础配置层
全大写 = 符号常量;分组归类、写注释;系统加载时即可调整,不是运行中可调。
"""
import os

# ================= 窗口与界面 =================
WINDOW_NAME   = "Design And Construction Controller - Made of GroupXII"
WINDOW_WIDTH, WINDOW_HEIGHT = 1400, 900

PANEL_BG    = (45, 45, 48)      # 深灰面板底
WINDOW_BG   = (30, 30, 32)      # 窗口底
TITLE_BAR   = (60, 90, 160)     # 面板标题栏(蓝)
BTN_GRAY    = (90, 90, 95)
BTN_GREEN   = (60, 170, 60)
BTN_RED     = (60, 60, 200)
BTN_BLUE    = (170, 100, 40)
BTN_DARK    = (55, 55, 60)
TEXT_WHITE  = (240, 240, 240)
TEXT_YELLOW = (0, 220, 255)
TEXT_GREEN  = (80, 220, 120)

# ================= 相机 =================
# 字符串 = 虚拟相机(填素材图片路径);整数 = OpenCV 物理摄像头编号(0/1/2)
CAMERA_SOURCE   =0
VIRTUAL_FPS_MS  = 30            # 虚拟相机每 30ms 出一张图,模拟 30fps
CANVAS_W, CANVAS_H = 640, 480

# ================= 视觉算法参数 =================
ROI_RECT          = [60, 60, 520, 360]     # [x, y, w, h] 只对小区域跑算法
TEMPLATE_PATHS    = ["icon0.png", "icon1.png", "icon2.png"]  # 三个图样模板
ORB_NFEATURES     = 1000
ANGLE_ERROR_LIMIT = 15.0                   # 角度偏角容差(超过判不合格)
# HSV 颜色范围(红色跨 0 度,需双区间)
LOWER_RED  = [0, 100, 100];  UPPER_RED  = [10, 255, 255]
LOWER_RED2 = [160, 100, 100]; UPPER_RED2 = [179, 255, 255]
LOWER_BLUE = [100, 80, 50];  UPPER_BLUE = [130, 255, 255]

# ================= 串口通信 =================
SERIAL_PORT = "COM7"
BAUD_RATE   = 9600
BAUD_CHOICES = [9600, 115200]
HEARTBEAT_INTERVAL_S = 1.0     # 心跳包周期

# ================= 流程状态机 =================
FLOW_STEPS        = ["智能识别", "滑台移动", "装配任务", "滑台返回", "完成"]
FLOW_DWELL_S      = [4.0, 3.0, 6.0, 3.0]   # 各步骤停留时长(模拟机构动作)
FSM_CONFIRM_FRAMES = 5         # 连续识别 N 帧才确认(时域低通滤波)
FSM_LOST_FRAMES    = 10        # 丢失容错帧数

# ================= 装配条件可选项 =================
COLOR_CHOICES = ["红色", "蓝色", "无要求"]
# 0号icon0，1号icon1，2号icon2
ICON_CHOICES = ["图标1","图标2","图标3"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
