# drivers.py
import cv2
import threading
import queue
import time
import numpy as np
import config

class ThreadedCamera:
    def __init__(self, camera_source=None):
        self.q = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        
        # 读取彩色实物图
        self.mock_base_frame = cv2.imread(config.TEST_IMAGE_PATH)
        if self.mock_base_frame is None:
            raise FileNotFoundError(f"❌ 找不到图片 {config.CAMERA_INDEX}")
        
        # 🔥 核心修改：保持原始比例，将宽高限制在 600 以内
        h, w = self.mock_base_frame.shape[:2]
        scale = 600.0 / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        self.mock_base_frame = cv2.resize(self.mock_base_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # 获取尺寸和中心点
        self.h, self.w = self.mock_base_frame.shape[:2]
        self.center = (self.w // 2, self.h // 2)

        # 创建一个工业风灰色背景画布
        self.canvas_w, self.canvas_h = 800, 800
        self.canvas = np.full((self.canvas_h, self.canvas_w, 3), (60, 60, 60), dtype=np.uint8)

        self.thread = threading.Thread(target=self._producer_loop, daemon=True)
        self.thread.start()

    def _producer_loop(self):
        angle = 0
        while not self.stop_event.is_set():
            angle = (angle + 1.0) % 360
            
            # 计算旋转矩阵
            M = cv2.getRotationMatrix2D(self.center, angle, 1.0)
            
            # 仅旋转，边界填黑
            rotated_img = cv2.warpAffine(self.mock_base_frame, M, (self.w, self.h))
            
            # 🔥 把旋转后的图片居中贴到灰色大画布上
            canvas_copy = self.canvas.copy()
            
            # 计算居中偏移量
            x_offset = (self.canvas_w - self.w) // 2
            y_offset = (self.canvas_h - self.h) // 2
            
            # 覆盖到画布
            canvas_copy[y_offset:y_offset+self.h, x_offset:x_offset+self.w] = rotated_img

            # 队列更新
            if not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(canvas_copy)
            
            time.sleep(0.03)

    def read(self):
        try:
            return True, self.q.get(timeout=0.2)
        except queue.Empty:
            return False, None

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=1.0)