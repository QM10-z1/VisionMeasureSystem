# core.py
import cv2
import numpy as np
import math
import config

class VisionProcessor:
    def __init__(self):
        self.template_img = cv2.imread(config.TEMPLATE_PATH)
        if self.template_img is None:
            raise FileNotFoundError(f"❌ 找不到模版 {config.TEMPLATE_PATH}")

        self.orb = cv2.ORB_create(nfeatures=config.ORB_NFEATURES)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        self.temp_h, self.temp_w = self.template_img.shape[:2]
        
        # 离线提取图2的特征
        self.temp_kp, self.temp_des = self.orb.detectAndCompute(self.template_img, None)
        
        # 🔥 核心修改：提取模版中所有的外边缘轮廓
        self.template_contours = self._extract_template_edges(self.template_img)

    def _extract_template_edges(self, img):
        """提取模版图里所有真实的图案边缘"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 二值化（反转黑底白字，便于提取白色图案的边缘）
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        
        # 提取所有外部轮廓
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        # 过滤掉面积太小的噪点，只保留主要图案（如外圈虚线和丝带）
        valid_contours = [c for c in contours if cv2.contourArea(c) > 100]
        
        return valid_contours

    def process_frame(self, frame):
        is_detected = False
        theta = 0.0
        cx, cy = 0, 0
        score = 0.0
        # 用于存储投影后的轮廓列表
        self.last_projected_contours = []

        kp, des = self.orb.detectAndCompute(frame, None)
        if des is None or len(kp) < 10:
            return is_detected, theta, cx, cy, score

        matches = self.matcher.knnMatch(self.temp_des, des, k=2)
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < config.RATIO_TEST_THRESH * n.distance:
                    good_matches.append(m)

        if len(good_matches) < 10:
            return is_detected, theta, cx, cy, score

        src_pts = np.float32([self.temp_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # 计算单应性矩阵
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, config.RANSAC_REPROJ_THRESH)
        
        if H is not None and mask is not None:
            score = np.sum(mask) / len(mask)
            
            if score > 0.2: 
                is_detected = True
                
                # 🔥 核心修改：将提取到的每一条模版轮廓，都通过 H 矩阵映射到实际图像上
                for contour in self.template_contours:
                    # 转换为 float32 格式并添加维度，用于透视变换
                    contour_float = contour.astype(np.float32).reshape(-1, 1, 2)
                    # 投影
                    projected_contour = cv2.perspectiveTransform(contour_float, H)
                    # 存入列表供 UI 绘制
                    self.last_projected_contours.append(np.int32(projected_contour))

                # 算中心点
                temp_center = np.float32([[self.temp_w / 2, self.temp_h / 2]]).reshape(-1, 1, 2)
                projected_center = cv2.perspectiveTransform(temp_center, H)
                cx, cy = int(projected_center[0][0][0]), int(projected_center[0][0][1])

                # 算旋转角
                temp_top_mid = np.float32([[self.temp_w / 2, 0]]).reshape(-1, 1, 2)
                projected_top_mid = cv2.perspectiveTransform(temp_top_mid, H)
                dx = projected_top_mid[0][0][0] - cx
                dy = projected_top_mid[0][0][1] - cy
                angle_rad = math.atan2(dy, dx)
                theta = math.degrees(angle_rad) + 90.0 
                
                if theta > 90:
                    theta -= 180
                elif theta < -90:
                    theta += 180

        return is_detected, theta, cx, cy, score