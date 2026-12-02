# core.py
import cv2
import numpy as np
import math
import config

class VisionProcessor:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=config.ORB_NFEATURES)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        self.templates = []
        for path in config.TEMPLATE_PATHS:
            img = cv2.imread(path)
            if img is None:
                continue
            kp, des = self.orb.detectAndCompute(img, None)
            self.templates.append({
                "img": img, "kp": kp, "des": des, 
                "h": img.shape[0], "w": img.shape[1]
            })
            
        self.last_projected_contours = []

    def process_frame(self, frame):
        is_detected = False
        theta = 0.0
        cx, cy = 0, 0
        score = 0.0
        self.last_projected_contours = []
        matched_template_index = -1

        kp, des = self.orb.detectAndCompute(frame, None)
        if des is None or len(kp) < 10:
            return is_detected, theta, cx, cy, score, matched_template_index

        best_score = 0
        best_H = None
        best_temp_w, best_temp_h = 0, 0
        
        # 模版匹配
        for i, temp in enumerate(self.templates):
            matches = self.matcher.knnMatch(temp["des"], des, k=2)
            good_matches = [m for m_n in matches if len(m_n) == 2 for m, n in [m_n] if m.distance < config.RATIO_TEST_THRESH * n.distance]

            if len(good_matches) < 10:
                continue

            src_pts = np.float32([temp["kp"][m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, config.RANSAC_REPROJ_THRESH)
            if H is not None and mask is not None:
                current_score = np.sum(mask) / len(mask)
                if current_score > best_score:
                    best_score = current_score
                    best_H = H
                    best_temp_w = temp["w"]
                    best_temp_h = temp["h"]
                    matched_template_index = i

        if best_H is not None and best_score > 0.2:
            is_detected = True
            score = best_score
            
            temp_center = np.float32([[best_temp_w / 2, best_temp_h / 2]]).reshape(-1, 1, 2)
            projected_center = cv2.perspectiveTransform(temp_center, best_H)
            cx, cy = int(projected_center[0][0][0]), int(projected_center[0][0][1])

            # 局部 ROI
            r = 150
            roi_x1, roi_y1 = max(0, cx - r), max(0, cy - r)
            roi_x2, roi_y2 = min(frame.shape[1], cx + r), min(frame.shape[0], cy + r)
            roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
            
            if roi.size > 0:
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                
                # 高斯滤波去噪
                gray_roi = cv2.GaussianBlur(gray_roi, (3, 3), 0)
                
                # Otsu 自适应二值化
                _, thresh = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
                
                # 🔥 新增：形态学闭运算（让断开的笔画连起来，同时消除白色噪点）
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
                thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                
                contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                
                valid_contours = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    # 稍微放宽面积门槛，从10降到5，让一些细小的笔画被保留
                    if 5 < area < 2000: 
                        M = cv2.moments(cnt)
                        if M["m00"] != 0:
                            cnt_cx = int(M["m10"] / M["m00"]) + roi_x1
                            cnt_cy = int(M["m01"] / M["m00"]) + roi_y1
                            dist = math.hypot(cnt_cx - cx, cnt_cy - cy)
                            
                            # 放宽距离限制到 130，但外圈依然会过滤掉
                            if dist < 130:
                                cnt[:, 0, 0] += roi_x1
                                cnt[:, 0, 1] += roi_y1
                                valid_contours.append(cnt)
                self.last_projected_contours = valid_contours

            # 算角度
            temp_top_mid = np.float32([[best_temp_w / 2, 0]]).reshape(-1, 1, 2)
            projected_top_mid = cv2.perspectiveTransform(temp_top_mid, best_H)
            dx = projected_top_mid[0][0][0] - cx
            dy = projected_top_mid[0][0][1] - cy
            theta = math.degrees(math.atan2(dy, dx)) + 90.0 
            
            if theta > 90: theta -= 180
            elif theta < -90: theta += 180

        return is_detected, theta, cx, cy, score, matched_template_index