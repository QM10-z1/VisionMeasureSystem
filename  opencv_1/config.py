"""集中配置：硬件未知时默认使用虚拟相机，禁止自动连接真实设备。"""
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"

@dataclass
class CameraConfig:
    mode: str = "mock"             # mock / opencv；工业相机SDK适配后再扩展 vendor
    source: object = "virtual"     # 字符串=虚拟相机；数字=OpenCV 相机 index
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30

@dataclass
class VisionConfig:
    roi: tuple = (250, 100, 700, 520)  # x, y, w, h
    min_area: int = 1200
    confirm_frames: int = 5
    release_frames: int = 8
    orb_features: int = 1200
    min_good_matches: int = 12
    min_inliers: int = 9
    min_label_score: float = 0.45   # RANSAC 内点比例下限
    angle_gate_enabled: bool = False
    angle_tolerance_deg: float = 15.0
    # 位置门控：工件中心必须落在中心窗口内才允许锁定，挡住移动途中提前 PASS
    center_x: int = 640
    center_y: int = 360
    position_tol_x: int = 100
    position_tol_y: int = 100
    # HSV范围须用真实物料/现场光源重新标定
    color_ranges: dict = None

    def __post_init__(self):
        if self.color_ranges is None:
            self.color_ranges = {
                "red": [((0, 80, 60), (10, 255, 255)),
                        ((170, 80, 60), (179, 255, 255))],
                "green": [((35, 60, 50), (85, 255, 255))],
                "blue": [((90, 60, 50), (135, 255, 255))],
            }

@dataclass
class SerialConfig:
    enabled: bool = False          # 未确认协议前必须保持 False
    port: str = ""
    baudrate: int = 115200         # 示例值
    timeout: float = 0.05

CAMERA = CameraConfig()
VISION = VisionConfig()
SERIAL = SerialConfig()

CAMERA.source = "query.png"          # 虚拟相机播放这张（待检测图）
LABEL_TEMPLATES = {
    "label_1": TEMPLATE_DIR / "label_1.png",   # 标准模板
}
EXPECTED_COLOR = "red"
EXPECTED_LABEL = "label_1"