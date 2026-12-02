# main.py
import cv2
import config
from drivers import ThreadedCamera
from core import VisionProcessor
from messages import SerialMessagePacker

class VisualTrigger:
    def __init__(self):
        self.current_state = "IDLE"
        self.verify_counter = 0
        self.lost_counter = 0
        self.fire_locked = False

    def update(self, is_detected, is_qualified):
        if is_detected:
            self.lost_counter = 0
            if self.current_state == "IDLE":
                self.current_state = "VERIFYING"
                self.verify_counter = 1
            elif self.current_state == "VERIFYING":
                self.verify_counter += 1
                if self.verify_counter >= config.FSM_CONFIRM_THRESHOLD:
                    self.current_state = "TRIGGERED"
            elif self.current_state == "LOST":
                self.current_state = "VERIFYING"
        else:
            self.lost_counter += 1
            if self.lost_counter >= config.FSM_LOST_THRESHOLD:
                self.current_state = "IDLE"
                self.fire_locked = False
            elif self.lost_counter > 0:
                self.current_state = "LOST"

        if self.current_state == "TRIGGERED":
            if not self.fire_locked and is_qualified:
                self.fire_locked = True
                return True
        return False

def draw_3d_text(frame, text, pos, scale=0.7, front_color=(255, 255, 0), depth=2):
    """
    工业级 3D 立体字渲染
    :param depth: 立体字的厚度（错位像素）
    """
    x, y = pos
    
    # 1. 绘制右侧底部的真实投影 (偏黑，向右下角偏移)
    shadow_offset = depth + 1
    cv2.putText(frame, text, (x + shadow_offset, y + shadow_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 2) # 比较暗的颜色

    # 2. 绘制 3D 挤压厚度 (用较暗的底色，从后往前画)
    for i in range(depth, 0, -1):
        # 颜色随着厚度变化，越深越暗
        alpha = 1.0 - (i / depth)
        # 侧面颜色（稍微偏暗的亮色）
        side_color = (int(front_color[0] * 0.7), int(front_color[1] * 0.7), int(front_color[2] * 0.7))
        cv2.putText(frame, text, (x + i, y + i), 
                    cv2.FONT_HERSHEY_SIMPLEX, scale, side_color, 2)

    # 3. 绘制最前面的正面字体 (亮黄色 / 亮青色)
    cv2.putText(frame, text, (x, y), 
                cv2.FONT_HERSHEY_SIMPLEX, scale, front_color, 2)

def main():
    print("🚀 启动工业视觉测控上位机 (多模版匹配模式)...")
    
    camera = ThreadedCamera()
    processor = VisionProcessor()
    packer = SerialMessagePacker()
    trigger = VisualTrigger()

    last_logged_state = ""
    window_name = "Industrial Vision HMI (Mock Hardware)"
    
    while cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 0:
        success, frame = camera.read()
        if not success:
            continue

        is_detected, theta, cx, cy, score, matched_idx = processor.process_frame(frame)

        is_qualified = is_detected and (abs(theta) <= config.ANGLE_ERROR_LIMIT)
        current_state = trigger.update(is_detected, is_qualified)

        if current_state != last_logged_state:
            if current_state == "TRIGGERED" and trigger.fire_locked and is_qualified:
                dx = cx - (frame.shape[1] // 2)
                dy = cy - (frame.shape[0] // 2)
                packet = packer.pack(cmd_id=1, dx=dx, dy=dy, theta=theta)
                packer.send_stm8(packet)
                print(f"🔥【高精度击发】FSM 达标！匹配模版: {matched_idx+1} | 偏角: {theta:+.2f}°")
            elif current_state == "LOST":
                print("▲ [FSM 跃迁] 目标断触, 进入容错记忆态")
            elif current_state == "IDLE":
                print("▲ [FSM 跃迁] 系统重归 IDLE, 释放物理自锁")
            last_logged_state = current_state

        if is_detected and len(processor.last_projected_contours) > 0:
            cv2.drawContours(frame, processor.last_projected_contours, -1, (0, 255, 0), 1)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        # 渲染 UI
                # 渲染 UI
        hud_text = f"State: {trigger.current_state} | Lock: {trigger.fire_locked} | Angle: {theta:+.1f} deg"
        draw_3d_text(frame, hud_text, (20, 40), front_color=(0, 255, 255), depth=3)

        match_text = f"Matched Frame: {matched_idx + 1}" if is_detected else "No Match"
        draw_3d_text(frame, match_text, (20, 80), front_color=(255, 255, 0), depth=2)

        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("🛑 正在安全关闭系统...")
    camera.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()