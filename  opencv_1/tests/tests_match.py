"""离线验证：模板 vs 检测图 ORB 匹配 + RANSAC 角度。"""
import cv2
import numpy as np

TEMPLATE = "../templates/label_1.png"
QUERY = "../templates/query.png"

orb = cv2.ORB_create(nfeatures=1200)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

tpl = cv2.imread(TEMPLATE, cv2.IMREAD_GRAYSCALE)
query = cv2.imread(QUERY, cv2.IMREAD_GRAYSCALE)

if tpl is None:
    raise FileNotFoundError(f"模板图找不到：{TEMPLATE}")
if query is None:
    raise FileNotFoundError(f"检测图找不到：{QUERY}")

kp_tpl, des_tpl = orb.detectAndCompute(tpl, None)
kp_q, des_q = orb.detectAndCompute(query, None)

if des_tpl is None or des_q is None:
    print("某张图没有检测到特征点")
    exit()

pairs = matcher.knnMatch(des_tpl, des_q, k=2)
good = [m for pair in pairs if len(pair) == 2
        for m, n in [pair] if m.distance < 0.75 * n.distance]

print(f"good matches = {len(good)}")

if len(good) >= 8:
    src = np.float32([kp_tpl[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_q[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    inliers = int(inlier_mask.sum())
    print(f"inliers = {inliers}")

    if H is not None and inliers >= 6:
        angle = np.degrees(np.arctan2(H[1, 0], H[0, 0]))
        print(f"旋转角度 ≈ {angle:.1f}°")
        vis = cv2.drawMatches(tpl, kp_tpl, query, kp_q, good, None,
                               flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imshow("ORB Match", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
else:
    print("匹配点不足，匹配失败")