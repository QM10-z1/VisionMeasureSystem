# config.py

# ================= 硬件与通信配置 =================
# 待检测图像（虚拟相机会读取这张图并旋转）
TEST_IMAGE_PATH = "assets/template.jpg" 

# 你的三个模版文件
TEMPLATE_PATHS = [
    "assets/frame_01.jpg",
    "assets/frame_02.jpg",
    "assets/frame_03.jpg"
]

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