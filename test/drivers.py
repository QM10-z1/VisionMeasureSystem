# -*- coding: utf-8 -*-
"""drivers.py —— 第二层:硬件驱动层
抹平不同相机差异:不管真/假相机,read() 都返回 (bool, frame)。
虚拟相机必须自写代码、模仿真实相机接口;素材缺失时自画一张兜底。
"""
import time
import threading
import queue
import cv2
import numpy as np
import config


def _make_fallback_image(w, h, label="MOCK"):
    """素材缺失时的兜底图:灰底 + 旋转的彩色圆盘,模拟传送带上的零件。"""
    img = np.full((h, w, 3), 60, np.uint8)
    cv2.circle(img, (w // 2, h // 2), 90, (60, 60, 200), -1)      # 红盘
    cv2.circle(img, (w // 2, h // 2), 55, (200, 180, 40), -1)      # 黄芯(物块A)
    cv2.putText(img, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2)
    return img


class MockCamera:
    """虚拟相机:仿射变换让模板图持续慢速旋转+平移,模拟 30fps 真实工况。"""

    def __init__(self, source, width=config.CANVAS_W, height=config.CANVAS_H):
        self.w, self.h = width, height
        img = cv2.imread(str(source)) if isinstance(source, str) else None
        if img is None:
            img = _make_fallback_image(width, height)
        self.base = cv2.resize(img, (width, height))
        self.angle = 0.0
        self.t = 0.0
        self._open = True

    def is_open(self):
        return self._open

    def read(self):
        """对齐真实相机接口:返回 (成功标志, 图片)。"""
        if not self._open:
            return False, None
        self.angle = (self.angle + 0.2) % 360          # 每帧 +0.2°,缓慢旋转
        self.t += 0.05
        dx = int(40 * np.sin(self.t))                  # 利萨茹式往复平移
        dy = int(25 * np.sin(2 * self.t + 1.0))
        M = cv2.getRotationMatrix2D((self.w // 2, self.h // 2), self.angle, 1.0)
        M[0, 2] += dx; M[1, 2] += dy
        frame = cv2.warpAffine(self.base, M, (self.w, self.h),
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 40, 40))
        return True, frame

    def release(self):
        self._open = False


class ThreadedCamera:
    """多线程相机(生产者—消费者 + LIFO 丢帧退化):
    队列 maxsize=1,满则清旧换新,保证主线程拿到的永远是最新一帧(延迟<一帧)。"""

    def __init__(self, camera_source):
        if isinstance(camera_source, str):
            self.cap = MockCamera(camera_source)
        else:
            cap = cv2.VideoCapture(camera_source)
            self.cap = cap if cap.isOpened() else MockCamera("missing")
        self.q = queue.Queue(maxsize=1)                # 关键:深度锁死为 1
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._producer_loop, daemon=True)
        self._thread.start()

    def _producer_loop(self):
        while not self._stop.is_set():                 # 生产者:只管抓图入队
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            if not self.q.empty():                     # 丢帧退化:倒掉旧菜换新菜
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)
            time.sleep(config.VIRTUAL_FPS_MS / 1000.0)

    def read(self):
        """主线程极速消费接口。"""
        try:
            return True, self.q.get(timeout=0.2)
        except queue.Empty:
            return False, None

    def release(self):
        """询问式优雅停机 + 释放句柄,避免二次运行报 Device busy。"""
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()


if __name__ == "__main__":      # 模块自测:单独运行 python drivers.py
    cam = ThreadedCamera(config.CAMERA_SOURCE)
    for _ in range(30):
        ok, f = cam.read()
        assert ok and f is not None
    cam.release()
    print("drivers.py 自测通过")
