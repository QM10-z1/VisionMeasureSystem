# config.py

# ================= 硬件与通信配置 =================
# 按照你的截图，template.jpg 是红底实物图，frame_01.jpg 是黑白图
CAMERA_INDEX = "assets/template.jpg"  # 读取彩色实物图（旋转它）
TEMPLATE_PATH = "assets/frame_01.jpg" # 读取黑白图作为模版（匹配它）

SERIAL_PORT = "COM3"
BAUD_RATE = 115200

# ================= 视觉处理参数 =================
ORB_NFEATURES = 2000
RATIO_TEST_THRESH = 0.75
RANSAC_REPROJ_THRESH = 5.0

# ================= 状态机与控制门槛 =================
ANGLE_ERROR_LIMIT = 15.0     
FSM_CONFIRM_THRESHOLD = 5     
FSM_LOST_THRESHOLD = 10       