"""算法层：HSV颜色、ORB标签、RANSAC角度、坐标还原和视觉触发状态机。"""
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
import cv2, numpy as np

@dataclass
class VisionResult:
    detected: bool = False
    color: str = "unknown"
    label: str = "unknown"
    angle_deg: float = 0.0
    center: tuple = (0,0)
    qualified: bool = False
    reason: str = "FEATURE_LOST"
    color_score: float = 0.0
    label_score: float = 0.0

class VisionProcessor:
    def __init__(self, cfg, templates):
        self.cfg = cfg
        self.orb = cv2.ORB_create(nfeatures=cfg.orb_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.templates = {}
        for name, path in templates.items():
            p = Path(path)
            if p.exists():
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    kp, des = self.orb.detectAndCompute(img, None)
                    if des is not None and len(kp) >= 4:
                        self.templates[name] = (kp, des)

    def _color_mask(self, roi):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        masks = {}
        for name, ranges in self.cfg.color_ranges.items():
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for low, high in ranges:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(low), np.array(high)))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            masks[name] = mask
        return masks

    def _label_match(self, gray):
        kp_scene, des_scene = self.orb.detectAndCompute(gray, None)
        if des_scene is None:
            return "unknown", 0.0, 0.0
        best = ("unknown", 0.0, 0.0)
        for name, (kp_tpl, des_tpl) in self.templates.items():
            pairs = self.matcher.knnMatch(des_tpl, des_scene, k=2)
            good = [m for pair in pairs if len(pair)==2
                    for m,n in [pair] if m.distance < .75*n.distance]
            if len(good) < self.cfg.min_good_matches:
                continue
            src = np.float32([kp_tpl[m.queryIdx].pt for m in good]).reshape(-1,1,2)
            dst = np.float32([kp_scene[m.trainIdx].pt for m in good]).reshape(-1,1,2)
            H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if H is None or inlier_mask is None:
                continue
            inliers = int(inlier_mask.sum())
            score = inliers / max(1,len(good))
            if inliers >= self.cfg.min_inliers and score > best[1]:
                angle = float(np.degrees(np.arctan2(H[1,0], H[0,0])))
                best = (name, score, angle)
        return best

    def process_frame(self, frame, expected_color=None, expected_label=None):
        x,y,w,h = self.cfg.roi
        roi = frame[max(0,y):min(frame.shape[0],y+h), max(0,x):min(frame.shape[1],x+w)]
        if roi.size == 0:
            return VisionResult(reason="ROI_INVALID")
        masks = self._color_mask(roi)
        candidates = []
        for color, mask in masks.items():
            contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if area >= self.cfg.min_area:
                    candidates.append((area,color,c,mask))
        if not candidates:
            return VisionResult(reason="FEATURE_LOST")
        area,color,contour,mask = max(candidates,key=lambda z:z[0])
        bx,by,bw,bh = cv2.boundingRect(contour)
        cx,cy = int(x+bx+bw/2), int(y+by+bh/2)  # ROI局部坐标还原为整图坐标
        # 标签只在候选物料区域内匹配，减少背景特征干扰
        obj = roi[by:by+bh,bx:bx+bw]
        gray = cv2.cvtColor(obj,cv2.COLOR_BGR2GRAY)
        label, label_score, angle = self._label_match(gray)
        color_ok = expected_color is None or color == expected_color
        label_ok = expected_label is None or label == expected_label
        angle_ok = (not self.cfg.angle_gate_enabled or abs(angle) <= self.cfg.angle_tolerance_deg)
        # 位置门控：工件中心必须落在中心窗口内，挡住移动途中提前 PASS
        position_ok = (abs(cx - self.cfg.center_x) <= self.cfg.position_tol_x and
                       abs(cy - self.cfg.center_y) <= self.cfg.position_tol_y)
        # 标签必须真正可信：非 unknown、名称对上、且 RANSAC 内点比例够高
        min_label_score = self.cfg.min_label_score
        strong_match = label != "unknown" and label_score >= min_label_score
        qualified = bool(color_ok and label_ok and angle_ok and strong_match and position_ok)
        reason = ("COLOR_MISMATCH" if not color_ok else
                  "LABEL_MISMATCH" if not label_ok else
                  "ANGLE_ERROR" if not angle_ok else
                  "OFF_CENTER" if not position_ok else
                  "LABEL_WEAK" if not strong_match else
                  "LABEL_UNCONFIRMED" if label == "unknown" else "PASS")
        color_score = min(1.0, area/max(1,roi.shape[0]*roi.shape[1]*.08))
        return VisionResult(True,color,label,angle,(cx,cy),qualified,reason,color_score,label_score)

class TriggerState(Enum):
    IDLE = auto()
    VERIFYING = auto()
    TRIGGERED = auto()
    LOST = auto()


class VisualTrigger:
    """单个工件只产生一次视觉事件；离开ROI连续若干帧后才解除锁定。"""
    def __init__(self, confirm_frames=5, release_frames=8):
        self.confirm_frames, self.release_frames = confirm_frames, release_frames
        self.state = TriggerState.IDLE
        self.pass_count = self.absent_count = 0
        self.fire_locked = False

    def reset(self):
        """急停：回到 idle，清零计数，解除锁定。"""
        self.state = TriggerState.IDLE
        self.pass_count = 0
        self.absent_count = 0
        self.fire_locked = False

    def update(self, qualified, part_present):
        event = False
        if part_present:
            self.absent_count = 0
            if self.fire_locked:
                self.state = TriggerState.TRIGGERED
            elif qualified:
                self.pass_count += 1
                self.state = TriggerState.VERIFYING
                if self.pass_count >= self.confirm_frames:
                    self.fire_locked = True
                    self.state = TriggerState.TRIGGERED
                    event = True
            else:
                self.pass_count = 0
                self.state = TriggerState.VERIFYING
        else:
            self.pass_count = 0
            self.absent_count += 1
            self.state = TriggerState.LOST if self.fire_locked else TriggerState.IDLE
            if self.absent_count >= self.release_frames:
                self.fire_locked = False
                self.state = TriggerState.IDLE
        return event