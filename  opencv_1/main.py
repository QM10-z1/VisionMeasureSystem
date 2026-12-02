"""界面/调度层：HMI显示、订单选择、相机调度。鼠标点击按钮运行时切换真实/虚拟相机。"""
import cv2, time
from config import CAMERA, VISION, LABEL_TEMPLATES, EXPECTED_COLOR, EXPECTED_LABEL
from drivers import build_camera
from core import VisionProcessor, VisualTrigger, TriggerState

# 两个按钮矩形：(x, y, w, h)，画在窗口右上角
BTN_REAL = (880, 18, 150, 44)
BTN_MOCK = (1050, 18, 150, 44)

def hit(rect, x, y):
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh

def draw_button(frame, rect, text, active):
    rx, ry, rw, rh = rect
    bg = (0, 200, 0) if active else (170, 170, 170)   # 选中绿底，未选灰底
    cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), bg, -1)
    cv2.putText(frame, text, (rx + 14, ry + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

def main():
    # 启动默认按 config 建流；点按钮后在主循环里重建
    stream = build_camera(CAMERA.source).start()
    processor = VisionProcessor(VISION, LABEL_TEMPLATES)
    trigger = VisualTrigger(VISION.confirm_frames, VISION.release_frames)

    current_mode = "MOCK" if isinstance(CAMERA.source, str) else "REAL"
    switch_request = None  # 鼠标线程只置标志，主循环里真正切换

    def on_mouse(event, x, y, flags, param):
        nonlocal switch_request
        if event == cv2.EVENT_LBUTTONDOWN:
            if hit(BTN_REAL, x, y):
                switch_request = "real"
            elif hit(BTN_MOCK, x, y):
                switch_request = "mock"
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            trigger.reset()
            print("EMERGENCY STOP: reset to idle")

    win_name = "Full Automatic Assembly - Vision HMI"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)

    fps_t0, frames = time.time(), 0
    fps = 0.0
    try:
        while True:
            # 鼠标点了按钮：停旧流 -> 按选择重建新流 -> 复位 FSM
            if switch_request:
                try:
                    stream.stop()
                except Exception:
                    pass
                if switch_request == "real":
                    try:
                        stream = build_camera(CAMERA.index).start()
                        current_mode = "REAL"
                    except Exception as e:
                        print(f"[REAL CAM] 打开失败：{e}，已切回虚拟相机")
                        stream = build_camera(CAMERA.source).start()
                        current_mode = "MOCK"
                else:
                    stream = build_camera(CAMERA.source).start()
                    current_mode = "MOCK"
                trigger.reset()
                switch_request = None

            ok, frame = stream.read()
            if not ok or frame is None:
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue

            result = processor.process_frame(frame, EXPECTED_COLOR, EXPECTED_LABEL)
            event = trigger.update(result.qualified, result.detected)

            # 未锁定：黄圈固定中心；锁定(TRIGGERED)：绿圈跟随工件中心
            if trigger.state == TriggerState.TRIGGERED:
                cv2.circle(frame, result.center, 220, (0, 255, 0), 5)
            else:
                cv2.circle(frame, (640, 360), 195, (0, 255, 255), 2)

            frames += 1
            if time.time() - fps_t0 >= 1:
                fps = frames / (time.time() - fps_t0)
                frames = 0
                fps_t0 = time.time()

            # 右上角两个相机切换按钮
            draw_button(frame, BTN_REAL, "REAL CAM", current_mode == "REAL")
            draw_button(frame, BTN_MOCK, "MOCK CAM", current_mode == "MOCK")

            lines = [
                "VIRTUAL CAMERA  |  NOT REAL LABEL DATA",
                f"MODE: {current_mode}  FPS: {fps:.1f}",
                f"COLOR: {result.color}  LABEL: {result.label}",
                f"ANGLE: {result.angle_deg:.1f} deg  CENTER: {result.center}",
                f"RESULT: {result.reason}  STATE: {trigger.state.name}",
                "Click top-right buttons | ESC: quit | Double-click: reset",
            ]
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (20, 30 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 3)
                cv2.putText(frame, line, (20, 30 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)

            if result.detected:
                cv2.circle(frame, result.center, 6,
                           (0, 255, 0) if result.qualified else (0, 0, 255), -1)

            if event:
                print("VISION EVENT: one-shot qualified result; NOT a press command.")

            cv2.imshow(win_name, frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()