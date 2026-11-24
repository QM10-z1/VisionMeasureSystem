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

def main():
    print("🚀 启动工业视觉测控上位机 (纯软件仿真模式)...")
    
    camera = ThreadedCamera()
    processor = VisionProcessor()
    packer = SerialMessagePacker()
    trigger = VisualTrigger()

    last_logged_state = ""
    
    try:
        while True:
            success, frame = camera.read()
            if not success:
                continue

            is_detected, theta, cx, cy, score = processor.process_frame(frame)

            is_qualified = is_detected and (abs(theta) <= config.ANGLE_ERROR_LIMIT)
            current_state = trigger.update(is_detected, is_qualified)

            if current_state != last_logged_state:
                if current_state == "TRIGGERED" and trigger.fire_locked and is_qualified:
                    dx = cx - (frame.shape[1] // 2)
                    dy = cy - (frame.shape[0] // 2)
                    packet = packer.pack(cmd_id=1, dx=dx, dy=dy, theta=theta)
                    packer.send_stm8(packet)
                    print(f"🔥【高精度击发】FSM 达标！偏角: {theta:+.2f}°, 视觉得分: {score:.2f}")
                elif current_state == "LOST":
                    print("▲ [FSM 跃迁] 目标断触, 进入容错记忆态")
                elif current_state == "IDLE":
                    print("▲ [FSM 跃迁] 系统重归 IDLE, 释放物理自锁")
                last_logged_state = current_state

            # 画框
                        # 画框 (支持多条真实边缘轮廓)
            if is_detected and hasattr(processor, 'last_projected_contours') and len(processor.last_projected_contours) > 0:
                # 用 drawContours 一次性把所有真实的边缘线画出来
                cv2.drawContours(frame, processor.last_projected_contours, -1, (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            # OSD 文字
            hud_text = f"State: {trigger.current_state} | Lock: {trigger.fire_locked} | Angle: {theta:+.1f} deg"
            cv2.putText(frame, hud_text, (20, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            cv2.putText(frame, hud_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 1)

            cv2.imshow("Industrial Vision HMI (Mock Hardware)", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        print("🛑 正在安全关闭系统...")
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()