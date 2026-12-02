# -*- coding: utf-8 -*-
"""core.py —— 第二层:算法内核(纯计算,无 GUI、无硬件、无阻塞)
对外唯一接口:process_frame(frame) -> 结构化结果 dict。
升级算法时只改内部实现,接口不变。
"""
import cv2
import numpy as np
import config


class VisionProcessor:
    """四级漏斗:ROI 裁剪 -> 颜色初筛 -> 图样匹配 -> 姿态解算(角度)。"""

    def __init__(self, template_paths=None):
        cfg = dict(ROI=config.ROI_RECT,
                   lower_red=tuple(config.LOWER_RED), upper_red=tuple(config.UPPER_RED),
                   lower_red2=tuple(config.LOWER_RED2), upper_red2=tuple(config.UPPER_RED2),
                   lower_blue=tuple(config.LOWER_BLUE), upper_blue=tuple(config.UPPER_BLUE))
        self.roi = cfg["ROI"]
        self.lower_red, self.upper_red = cfg["lower_red"], cfg["upper_red"]
        self.lower_red2, self.upper_red2 = cfg["lower_red2"], cfg["upper_red2"]
        self.lower_blue, self.upper_blue = cfg["lower_blue"], cfg["upper_blue"]
        # 常驻资产在 __init__ 一次性注册(Warm Startup)
        self.templates = []
        for p in (template_paths or config.TEMPLATE_PATHS):
            t = cv2.imread(p, 0) if isinstance(p, str) else None
            if t is None:                               # 模板缺失:自画兜底图案
                t = np.zeros((80, 80), np.uint8)
                cv2.circle(t, (40, 40), 30, 255, 3)
                cv2.line(t, (40, 10), (40, 70), 255, 3)
            self.templates.append(t)

    # ---------- 私有方法(下划线开头,仅供内部调用) ----------
    def _crop_roi(self, frame):
        x, y, w, h = self.roi
        return frame[y:y + h, x:x + w]

    def _color_check(self, roi_img):
        """HSV 双掩膜(红跨 0 度)+ 形态学开运算去噪。返回 (颜色名, 掩膜)。"""
        hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
        m_r = cv2.add(cv2.inRange(hsv, self.lower_red, self.upper_red),
                      cv2.inRange(hsv, self.lower_red2, self.upper_red2))
        m_b = cv2.inRange(hsv, self.lower_blue, self.upper_blue)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        m_r = cv2.morphologyEx(m_r, cv2.MORPH_OPEN, kernel)
        m_b = cv2.morphologyEx(m_b, cv2.MORPH_OPEN, kernel)
        if cv2.countNonZero(m_r) >= cv2.countNonZero(m_b) and cv2.countNonZero(m_r) > 300:
            return "红色", m_r
        if cv2.countNonZero(m_b) > 300:
            return "蓝色", m_b
        return None, None

    def _match_icon(self, roi_gray):
        """三个图样模板逐一归一化匹配,取得分最高者。摄像头固定,尺度一致。"""
        best_id, best_score = -1, 0.0
        for i, tpl in enumerate(self.templates):
            th, tw = tpl.shape[:2]
            if roi_gray.shape[0] < th or roi_gray.shape[1] < tw:
                continue
            res = cv2.matchTemplate(roi_gray, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, _ = cv2.minMaxLoc(res)
            if mx > best_score:
                best_score, best_id = mx, i
        return best_id, best_score

    def _pose(self, mask):
        """最小外接矩形解算旋转角;局部坐标必须加回 ROI 偏移还原全局坐标。"""
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return 0.0, (0, 0)
        c = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
        theta = rect[2] if rect[2] <= 45 else rect[2] - 90
        (cx_l, cy_l), _ = rect[0], rect[1]
        x, y = self.roi[0], self.roi[1]
        return theta, (int(cx_l + x), int(cy_l + y))     # ⚠️ 必须加回偏移!

    # ---------- 对外唯一接口 ----------
    def process_frame(self, frame):
        """单帧进,结构化结果出。未识别 -> is_detected=False。"""
        roi_img = self._crop_roi(frame)
        color, mask = self._color_check(roi_img)
        if color is None:
            return {"is_detected": False, "color": None, "icon_id": -1,
                    "theta": 0.0, "cx": 0, "cy": 0, "score": 0.0}
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        icon_id, score = self._match_icon(gray)
        theta, (cx, cy) = self._pose(mask)
        return {"is_detected": score > 0.45, "color": color, "icon_id": icon_id,
                "theta": theta, "cx": cx, "cy": cy, "score": float(score)}


if __name__ == "__main__":      # 模块自测
    from drivers import MockCamera
    cam = MockCamera(config.CAMERA_SOURCE)
    vp = VisionProcessor()
    ok, frame = cam.read()
    print(vp.process_frame(frame))
    cam.release()
