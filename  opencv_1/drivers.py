"""设备层：虚拟相机、OpenCV相机和最新帧线程。"""
import cv2
import numpy as np
import threading, queue, time, math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"

class MockCamera:
    """虚拟相机：加载 query.png，工件从左侧中线缓慢平移到视野中心"""

    # ---- 运动/尺寸参数（可微调）----
    SCALE = 0.42          # 工件缩放：越小越完整不贴边
    MOVE_TICKS = 120      # 从左侧移到中心用多少帧（约 4s @30fps）
    HOLD_TICKS = 150      # 到达中心后停留多少帧（约 5s，供识别）
    START_X = -220        # 起点：左边缘外
    END_X = 640           # 终点：视野中心
    CY = 360              # 固定在垂直中线

    def __init__(self, width=1280, height=720, fps=30, query_name="query.png"):
        self.width = width
        self.height = height
        self.fps = fps
        self.delay = 1.0 / fps
        self.tick_count = 0

        # 加载待检测图
        query_path = BASE_DIR / "templates" / query_name
        self.query_img = cv2.imread(str(query_path))
        if self.query_img is None:
            print(f"[WARN] 找不到 {query_path}，使用空白图")
            self.query_img = np.full((height, width, 3), 235, dtype=np.uint8)
        self.q_h, self.q_w = self.query_img.shape[:2]

    def read(self):
        self.tick_count += 1

        # 纯色浅灰背景
        frame = np.full((self.height, self.width, 3), 235, dtype=np.uint8)

        # 缩放工件
        new_w, new_h = int(self.q_w * self.SCALE), int(self.q_h * self.SCALE)
        resized = cv2.resize(self.query_img, (new_w, new_h))

        # 水平直线平移：进入段左→中，停留段停在中心，然后循环
        cycle = self.MOVE_TICKS + self.HOLD_TICKS
        t = self.tick_count % cycle
        if t < self.MOVE_TICKS:
            p = t / self.MOVE_TICKS
            cx = int(self.START_X + (self.END_X - self.START_X) * p)
        else:
            cx = self.END_X
        cy = self.CY

        # 直接贴图，越界自动裁剪
        layer = np.zeros_like(frame)
        x0 = cx - new_w // 2
        y0 = cy - new_h // 2
        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        dx1 = min(self.width, x0 + new_w)
        dy1 = min(self.height, y0 + new_h)
        if dx1 > dx0 and dy1 > dy0:
            layer[dy0:dy1, dx0:dx1] = resized[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]

        # 只贴非黑区域
        mask = cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY) > 10
        frame[mask] = layer[mask]

        time.sleep(self.delay)
        return True, frame

    def release(self):
        pass

class OpenCVCamera:
    """仅适用于系统可识别为VideoCapture设备的相机；工业SDK设备需厂商适配器。"""
    def __init__(self, index=0, width=1280, height=720, fps=30):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开VideoCapture设备 index={index}")

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()


class LatestFrameCamera:
    """单帧队列，丢弃过期帧，避免算法处理旧图像（LIFO 丢帧退化）。"""
    def __init__(self, camera):
        self.camera = camera
        self.q = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        while not self.stop_event.is_set():
            ok, frame = self.camera.read()
            if not ok or frame is None:
                time.sleep(.02)
                continue
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.q.put_nowait(frame)
            except queue.Full:
                pass

    def read(self):
        """对外统一接口：返回 (ok, frame)，无新帧时 ok=False。"""
        try:
            return True, self.q.get_nowait()
        except queue.Empty:
            return False, None

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1)
        self.camera.release()


def build_camera(source, width=1280, height=720, fps=30):
    """
    相机工厂：
    - source 为字符串（图片/素材路径）→ 虚拟相机
    - source 为数字（0/1/2...）→ OpenCV 真实相机
    返回已包好 LIFO 线程的 LatestFrameCamera，直接 .start() 即可。
    """
    if isinstance(source, str):
        inner = MockCamera(width=width, height=height, fps=fps, query_name=source)
    else:
        inner = OpenCVCamera(index=source, width=width, height=height, fps=fps)
    return LatestFrameCamera(inner)