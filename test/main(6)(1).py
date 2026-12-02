# -*- coding: utf-8 -*-
"""main.py (v5-fixed) —— 数字孪生监控台
改动:孪生场景下移避开识别面板;颜色标签归一化兜底+原始值回显
"""
import os
import sys
import time
import datetime
import traceback
import cv2
import numpy as np
import base64
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import messages
from drivers import ThreadedCamera
from core import VisionProcessor

W, H = 1440, 900
BG     = (14, 20, 32)
LINE   = (90, 160, 220)
CYAN   = (255, 220, 60)
GREEN  = (90, 220, 90)
AMBER  = (60, 180, 255)
RED    = (70, 70, 235)
STEEL  = (140, 170, 200)
DIM    = (110, 130, 160)
TEXT   = (225, 235, 245)
GOLD   = (50, 200, 230)

F_T, F_M, F_S = 26, 18, 14
_FONTS, _FP = {}, None
for _p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
    if os.path.exists(_p):
        _FP = _p; break

# 颜色名 -> 色块(BGR)
COLOR_SWATCH = {"红色": RED, "蓝色": (210, 120, 30)}
# 各种颜色写法 -> 统一中文名(容错 core 返回英文/缩写/序号)
COLOR_ALIAS = {
    "红色": "红色", "red": "红色", "r": "红色", "红": "红色", "0": "红色",
    "蓝色": "蓝色", "blue": "蓝色", "b": "蓝色", "蓝": "蓝色", "1": "蓝色",
}

def norm_color(c):
    if c is None:
        return None
    raw = str(c).strip()
    if not raw:
        return None
    return COLOR_ALIAS.get(raw.lower(), COLOR_ALIAS.get(raw, None))

def _font(s):
    if s not in _FONTS:
        _FONTS[s] = ImageFont.truetype(_FP, s) if _FP else ImageFont.load_default()
    return _FONTS[s]

_OPS = []
def txt(s, org, size=F_M, color=TEXT, shadow=False):
    _OPS.append((s, org, size, color, shadow))

def alpha_rect(canvas, rect, color, a=0.6):
    x1, y1, x2, y2 = rect
    roi = canvas[y1:y2, x1:x2]
    if roi.size:
        cv2.addWeighted(np.full_like(roi, color), a, roi, 1 - a, 0, roi)

# ================= 图标资源(本地图片文件) =================
ICON_LIST = []
ICON_SIZE = (60, 60)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 👉 你的3个图标文件名,顺序对应订单从左到右
ICON_FILES = ["icon0.png", "icon1.png", "icon2.png"]

def _load_icon(path):
    if not os.path.exists(path):
        print(f"[WARN] 文件不存在: {path}")
        return None
    try:
        # 用 fromfile + imdecode 代替 cv2.imread,兼容中文路径
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            print(f"[WARN] 文件为空: {path}")
            return None
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception as e:
        print(f"[WARN] 读取异常 {path}: {e}")
        return None
    if img is None:
        print(f"[WARN] 解码失败(图片可能损坏/后缀不符): {path}")
        return None
    # 透明 PNG:把透明区域合成到深色底,避免黑块
    if img.ndim == 3 and img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        base = np.full((img.shape[0], img.shape[1], 3), (30, 42, 62), dtype=np.uint8)
        a3 = cv2.merge([a, a, a])
        img = np.where(a3 > 0, cv2.merge([b, g, r]), base)
    return cv2.resize(img, ICON_SIZE)

for fname in ICON_FILES:
    p1 = os.path.join(BASE_DIR, fname)                 # 同目录
    p2 = os.path.join(BASE_DIR, "icons", fname)       # icons 子目录
    path = p1 if os.path.exists(p1) else (p2 if os.path.exists(p2) else p1)
    ICON_LIST.append(_load_icon(path))
    if ICON_LIST[-1] is None:
        print(f"[WARN] 图标 {fname} 未找到或读取失败,已降级为圆圈占位")

def get_icon(idx):
    if 0 <= idx < len(ICON_LIST) and ICON_LIST[idx] is not None:
        return ICON_LIST[idx]
    return None
# ================= 状态 + 数字孪生仿真 =================
def default_state():
    return {
        "running": False, "paused": False, "flow_step": -1, "step_timer": 0.0,
        "confirm_cnt": 0, "flow_done": False,
        "serial_connected": False, "serial_port": config.SERIAL_PORT, "baud": config.BAUD_RATE,
        "order_icon": 0, "order_color": 0,
        "det": {"is_detected": False, "color": None, "icon_id": -1,
                "theta": 0.0, "cx": 0, "cy": 0, "score": 0.0},
        "log": [("INFO", "[系统] 数字孪生监控台启动")],
        "motor": "停止", "tuner_on": False,
        "drawer": False, "console": False,
        "cycles": 0, "takt_list": [], "cycle_start": None,
        "alarm": 0.0, "progress": 0.0,
        "sim": {"x": 200.0, "x_t": 200.0, "vel": 0.0,
                "flip": 0.0, "flip_t": 0.0,
                "press": 0.0, "press_t": 0.0, "press_hold": 0.0,
                "table": 0.0, "table_t": 0.0,
                "part": "slider", "slot": 0, "belt": 0.0},
    }

STATE = default_state()
POS = {0: 200, 1: 480, 2: 760}
TABLE_C = (1150, 600); TABLE_R = 95          # 下移 40px
FLIP_PIVOT = (880, 510); FLIP_L = 230        # 下移 40px

def log(msg, level="INFO"):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    STATE["log"].append((level, f"[{ts}] {msg}"))
    if len(STATE["log"]) > 300: STATE["log"] = STATE["log"][-300:]

def _clamp(v, a, b): return max(a, min(b, v))

def sim_update(dt):
    sm = STATE["sim"]
    if sm["vel"] != 0:
        sm["x"] = _clamp(sm["x"] + sm["vel"] * dt, 120, 900)
        sm["x_t"] = sm["x"]
    else:
        sm["x"] += _clamp(sm["x_t"] - sm["x"], -260 * dt, 260 * dt)
    sm["flip"] += _clamp(sm["flip_t"] - sm["flip"], -dt / 1.4, dt / 1.4)
    sm["press"] += _clamp(sm["press_t"] - sm["press"], -dt / 0.8, dt / 0.8)
    if sm["press"] >= 0.99 and sm["press_t"] == 1:
        sm["press_hold"] += dt
        if sm["press_hold"] > 3.0:
            sm["press_t"] = 0; sm["press_hold"] = 0.0
    else:
        sm["press_hold"] = 0.0
    sm["table"] += _clamp(sm["table_t"] - sm["table"], -120 * dt, 120 * dt)
    sm["belt"] = (sm["belt"] + dt * 60) % 40

# ================= 流程控制 =================
class FlowController:
    def __init__(self, packer, link):
        self.packer, self.link = packer, link

    def _send(self, cmd, name, **kw):
        p = self.packer.pack(cmd, **kw)
        self.link.send(p)
        log(f"下发 {name}: {p.hex(' ').upper()}", "OK")

    def update(self, dt, det):
        s, sm = STATE, STATE["sim"]
        if not s["running"] or s["paused"]:
            return
        step = s["flow_step"]
        if step < 0:
            s["flow_step"], s["step_timer"] = 0, 0.0
            s["cycle_start"] = time.time()
            sm.update({"x": POS[0], "x_t": POS[0], "flip_t": 0, "press_t": 0,
                       "table_t": 0, "part": "slider", "vel": 0})
            log("====== 新循环开始:位置1 智能识别 ======")
            return
        s["step_timer"] += dt
        sm = STATE["sim"]

        if step == 0:
            det_color = norm_color(det["color"])
            order_name = config.COLOR_CHOICES[s["order_color"]]
            matched = (det["is_detected"] and det["icon_id"] == s["order_icon"]
                       and det_color == order_name)
            if matched:
                s["confirm_cnt"] += 1
                if s["confirm_cnt"] >= config.FSM_CONFIRM_FRAMES:
                    log(f"识别确认:{config.ICON_CHOICES[det['icon_id']]}/{det['color']} "
                        f"θ={det['theta']:+.1f}° -> 滑台前往位置3")
                    sm["x_t"] = POS[2]
                    self._advance()
            else:
                if s["confirm_cnt"]: log("识别中断,计数回退(FSM 容错)", "WARN")
                s["confirm_cnt"] = 0
            s["progress"] = 0.05
        elif step == 1:
            s["progress"] = 0.05 + 0.25 * _clamp((sm["x"] - POS[0]) / (POS[2] - POS[0]), 0, 1)
            if abs(sm["x"] - POS[2]) < 2 and s["step_timer"] > 0.6:
                sm["flip_t"] = 1.0
                self._send(messages.CMD_FLIP, "翻转机构")
                self._advance()
        elif step == 2:
            if sm["flip"] > 0.98 and sm["part"] == "slider":
                sm["part"] = "slot"; sm["slot"] = int(round(sm["table_t"] / 180)) % 2
                log(f"零件放入 {sm['slot'] + 1} 号位")
            if sm["part"] == "slot" and sm["press_t"] == 0 and s["step_timer"] > 2.2 \
                    and sm["table"] == sm["table_t"]:
                sm["press_t"] = 1
                self._send(messages.CMD_PRESS, "冲压机构(保压3s)")
            if sm["part"] == "slot" and sm["press"] < 0.01 and sm["press_t"] == 0 \
                    and sm["press_hold"] == 0 and s["step_timer"] > 6.2:
                sm["table_t"] += 180
                sm["flip_t"] = 0
                sm["x_t"] = POS[0]
                self._send(messages.CMD_ROTATE, "旋转气缸")
                self._send(messages.CMD_MOTOR_REV, "滑台返回")
                self._advance()
            s["progress"] = 0.3 + 0.4 * min(1.0, s["step_timer"] / 6.5)
        elif step == 3:
            s["progress"] = 0.7 + 0.28 * _clamp((POS[2] - sm["x"]) / (POS[2] - POS[0]), 0, 1)
            if abs(sm["x"] - POS[0]) < 2:
                sm["part"] = "slider"
                self._advance()
        elif step == 4:
            s["flow_done"] = True; s["running"] = False
            s["cycles"] += 1
            if s["cycle_start"]:
                s["takt_list"].append(time.time() - s["cycle_start"])
                s["takt_list"] = s["takt_list"][-20:]
            s["progress"] = 1.0
            log(f"====== 循环 #{s['cycles']} 完成 ======", "OK")

    def _advance(self):
        STATE["flow_step"] += 1
        STATE["step_timer"] = 0.0
        n = STATE["flow_step"]
        if 0 < n < 4:
            log(f"------ {config.FLOW_STEPS[n]} ------")

    def reset(self, hard=False):
        s, sm = STATE, STATE["sim"]
        s["flow_step"], s["step_timer"], s["confirm_cnt"] = -1, 0.0, 0
        s["flow_done"], s["progress"] = False, 0.0
        sm.update({"x": POS[0], "x_t": POS[0], "vel": 0, "flip_t": 0, "press_t": 0,
                   "part": "slider"})
        if hard:
            s["running"], s["paused"] = False, False
            s["alarm"] = 0.0
            log("!! 急停复位:整机回空闲、激发锁释放", "ERR")

# ================= 线框绘制工具 =================
def wire(canvas, pts, color=LINE, th=2, closed=False):
    p = np.array(pts, np.int32)
    cv2.polylines(canvas, [p], closed, color, th, cv2.LINE_AA)

def circle(canvas, c, r, color=LINE, th=2):
    cv2.circle(canvas, c, r, color, th, cv2.LINE_AA)

def lamp(canvas, c, on, busy=False, r=7):
    col = GREEN if on and not busy else (AMBER if busy else RED)
    cv2.circle(canvas, c, r, col, -1)
    cv2.circle(canvas, c, r + 3, tuple(int(v * 0.5) for v in col), 1)

def flush(canvas):
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    for s_, org, size, color, shadow in _OPS:
        if shadow: dr.text((org[0] + 2, org[1] + 2), s_, font=_font(size), fill=(0, 0, 0))
        dr.text(org, s_, font=_font(size), fill=(color[2], color[1], color[0]))
    _OPS.clear()
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# ================= 数字孪生场景(整体下移 40px) =================
def draw_twin(canvas, t):
    s, sm = STATE, STATE["sim"]
    for gx in range(0, W, 60):
        cv2.line(canvas, (gx, 50), (gx, H - 100), (18, 26, 40), 1)
    for gy in range(50, H - 100, 60):
        cv2.line(canvas, (0, gy), (W, gy), (18, 26, 40), 1)

    # 输送机构 540~660
    wire(canvas, [(90, 540), (960, 540), (960, 660), (90, 660)], STEEL, 2, True)
    for i in range(22):
        bx = 100 + i * 40 + int(sm["belt"])
        if bx < 950:
            cv2.line(canvas, (bx, 600), (bx + 18, 600), DIM, 3)
    txt("输送机构 CONVEYOR", (100, 708), F_S, DIM)
    for i, px in POS.items():
        cv2.line(canvas, (px, 540), (px, 660), (60, 80, 110), 1)
        txt(f"位置{i+1}", (px - 26, 518), F_S,
            CYAN if (i == 2 and s["flow_step"] in (1, 2)) else DIM)
    circle(canvas, (120, 530), 6)
    txt("回零", (100, 492), F_S, DIM)

    # 丝杠滑台
    sx = int(sm["x"])
    cv2.rectangle(canvas, (sx - 80, 568), (sx + 80, 632), (30, 42, 60), -1)
    wire(canvas, [(sx - 80, 568), (sx + 80, 568), (sx + 80, 632), (sx - 80, 632)], CYAN, 2, True)
    cv2.rectangle(canvas, (sx - 80, 632), (sx + 80, 646), (50, 66, 92), -1)
    if sm["part"] == "slider":
        circle(canvas, (sx, 585), 26, GOLD, -1)
        circle(canvas, (sx, 585), 26, (20, 30, 45), 3)
        cv2.putText(canvas, f"{STATE['order_icon']+1}", (sx - 8, 593),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 30, 45), 2)
    busy = abs(sm["x_t"] - sm["x"]) > 2 or sm["vel"] != 0
    lamp(canvas, (sx, 556), True, busy)
    txt("丝杠滑台 SLIDER", (sx - 70, 680), F_S, DIM)

    # 翻转机构
    a = np.deg2rad(180 * sm["flip"] - 180)
    ex, ey = int(FLIP_PIVOT[0] + FLIP_L * np.cos(a)), int(FLIP_PIVOT[1] + FLIP_L * np.sin(a))
    cv2.line(canvas, FLIP_PIVOT, (ex, ey), AMBER, 6, cv2.LINE_AA)
    circle(canvas, FLIP_PIVOT, 10, STEEL, -1)
    circle(canvas, (ex, ey), 12, AMBER, 2)
    lamp(canvas, (FLIP_PIVOT[0], FLIP_PIVOT[1] - 26), sm["flip"] < 0.02, 0 < sm["flip"] < 1)
    txt(f"翻转机构 FLIP {int(sm['flip']*180)}°", (690, 486), F_S, DIM)
    if sm["part"] == "slot" and sm["flip"] > 0.05:
        circle(canvas, (ex, ey), 8, GOLD, 2)

    # 旋转转盘
    tc = TABLE_C
    circle(canvas, tc, TABLE_R, STEEL, 3)
    circle(canvas, tc, TABLE_R - 14, (50, 70, 100), 1)
    for k in range(2):
        ang = np.deg2rad(sm["table"] + k * 180)
        hx, hy = int(tc[0] + 55 * np.cos(ang)), int(tc[1] + 55 * np.sin(ang))
        circle(canvas, (hx, hy), 30, (40, 56, 80), -1)
        circle(canvas, (hx, hy), 30, CYAN if k == 0 else DIM, 2)
        txt(f"{k+1}号位", (hx - 26, hy + 44), F_S, CYAN if k == 0 else DIM)
        if sm["part"] == "slot" and sm["slot"] == k:
            circle(canvas, (hx, hy), 20, GOLD, -1)
            cv2.putText(canvas, f"{STATE['order_icon']+1}", (hx - 8, hy + 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 30, 45), 2)
    circle(canvas, tc, 8, STEEL, -1)
    lamp(canvas, (tc[0] + TABLE_R + 18, tc[1]), True, abs(sm["table_t"] - sm["table"]) > 1)
    txt("旋转机构 ROTARY HRQ7", (tc[0] - 110, tc[1] + TABLE_R + 30), F_S, DIM)

    # 冲压机构
    pcx = tc[0]
    cv2.rectangle(canvas, (pcx - 26, 400), (pcx + 26, 452), (40, 56, 80), -1)
    wire(canvas, [(pcx - 26, 400), (pcx + 26, 400), (pcx + 26, 452), (pcx - 26, 452)], STEEL, 2, True)
    rod_end = 452 + int(58 * sm["press"])
    cv2.rectangle(canvas, (pcx - 9, 390), (pcx + 9, rod_end), STEEL, -1)
    cv2.rectangle(canvas, (pcx - 30, rod_end), (pcx + 30, rod_end + 16),
                  AMBER if sm["press"] > 0 else STEEL, -1)
    wire(canvas, [(pcx - 60, 416), (pcx - 170, 416), (pcx - 170, 700), (pcx - 60, 700)], (45, 62, 88), 2)
    lamp(canvas, (pcx + 48, 426), sm["press"] == 0, sm["press"] > 0)
    txt("冲压机构 PRESS", (pcx - 76, 372), F_S, DIM)
    if sm["press"] > 0:
        txt(f"保压 {sm['press_hold']:.1f}s", (pcx - 40, rod_end + 26), F_S, AMBER)

    # 位置2 润滑(选做)
    circle(canvas, (POS[1], 510), 10, DIM, 1)
    txt("位置2 润滑(选做)", (POS[1] - 80, 480), F_S, DIM)

# ================= 订单票签 =================
PIP = (1090, 70, 1410, 310)

def draw_order_ticket(canvas):
    s = STATE
    x1, y1, x2, y2 = 20, 66, 306, 356
    alpha_rect(canvas, (x1, y1, x2, y2), (16, 24, 40), 0.88)
    wire(canvas, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], LINE, 1, True)
    txt("◈ 生产订单 ORDER", (x1 + 16, y1 + 12), F_M, CYAN)
    txt(datetime.datetime.now().strftime("%Y-%m-%d"), (x1 + 16, y1 + 40), F_S, DIM)
    txt("图样要求", (x1 + 16, y1 + 72), F_S, DIM)
    for i in range(3):
        bx = x1 + 16 + i * 92
        sel = i == s["order_icon"]
        cv2.rectangle(canvas, (bx, y1 + 94), (bx + 80, y1 + 168), (30, 42, 62), -1)
        wire(canvas, [(bx, y1 + 94), (bx + 80, y1 + 94), (bx + 80, y1 + 168), (bx, y1 + 168)],
             CYAN if sel else (60, 80, 110), 2 if sel else 1, True)

        icon_img = get_icon(i)
        if icon_img is not None:
            ix, iy = bx + 10, y1 + 104
            canvas[iy:iy + ICON_SIZE[1], ix:ix + ICON_SIZE[0]] = icon_img
        else:
            circle(canvas, (bx + 40, y1 + 126), 20, GOLD if sel else DIM, 2)
            txt(f"#{i + 1}", (bx + 28, y1 + 146), F_S, TEXT if sel else DIM)

        BUTTONS.append({"id": f"ord_icon{i}", "rect": (bx, y1 + 94, bx + 80, y1 + 168)})
    txt("颜色要求", (x1 + 16, y1 + 186), F_S, DIM)
    for i, c in enumerate(["红色", "蓝色"]):
        bx = x1 + 16 + i * 92
        sel = i == s["order_color"]
        col = RED if i == 0 else (210, 120, 30)
        cv2.rectangle(canvas, (bx, y1 + 208), (bx + 80, y1 + 248), col if sel else (40, 50, 68), -1)
        wire(canvas, [(bx, y1 + 208), (bx + 80, y1 + 208), (bx + 80, y1 + 248), (bx, y1 + 248)],
             CYAN if sel else (60, 80, 110), 2 if sel else 1, True)
        txt(c, (bx + 20, y1 + 218), F_S, BG if sel else TEXT)
        BUTTONS.append({"id": f"ord_color{i}", "rect": (bx, y1 + 208, bx + 80, y1 + 248)})

    ok = s["det"]["is_detected"]
    det_cn = norm_color(s["det"]["color"])
    cur_color = det_cn if det_cn else (s["det"]["color"] if ok else None)
    txt("当前识别: " + (f"{config.ICON_CHOICES[s['det']['icon_id']]} / {cur_color}"
        if ok else "等待目标..."), (x1 + 16, y1 + 266), F_S, GREEN if ok else DIM)

# ================= 实际识别结果面板(左上) =================
def draw_recognition_panel(canvas):
    s, d = STATE, STATE["det"]
    x1, y1, x2, y2 = 20, 372, 306, 520
    alpha_rect(canvas, (x1, y1, x2, y2), (16, 24, 40), 0.88)
    wire(canvas, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], LINE, 1, True)
    txt("◈ 实际识别 RESULT", (x1 + 16, y1 + 12), F_M, CYAN)

    ok = d["is_detected"]
    # 图标缩略图
    ix1, iy1, ix2, iy2 = x1 + 16, y1 + 46, x1 + 76, y1 + 106
    cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), (30, 42, 62), -1)
    wire(canvas, [(ix1, iy1), (ix2, iy1), (ix2, iy2), (ix1, iy2)], LINE, 1, True)
    if ok:
        icon = get_icon(d["icon_id"])
        if icon is not None:
            sw, sh = ix2 - ix1 - 8, iy2 - iy1 - 8
            icon_small = cv2.resize(icon, (sw, sh))
            canvas[iy1 + 4:iy1 + 4 + sh, ix1 + 4:ix1 + 4 + sw] = icon_small
        else:
            txt(f"#{d['icon_id']+1}" if d["icon_id"] >= 0 else "?",
                (ix1 + 18, iy1 + 24), F_M, TEXT)
    else:
        txt("—", (ix1 + 24, iy1 + 24), F_M, DIM)

    # 右侧:颜色(归一化,失败回显原始值) / 角度
    tx = ix2 + 16
    cn = norm_color(d["color"])
    if ok and cn:
        color_name, col = cn, COLOR_SWATCH[cn]
    elif ok and d["color"] is not None:
        color_name, col = str(d["color"]), DIM
    else:
        color_name, col = "未知", DIM
    cv2.rectangle(canvas, (tx, y1 + 50), (tx + 22, y1 + 68), col, -1)
    txt(f"颜色: {color_name}", (tx + 30, y1 + 50), F_S, TEXT)

    theta_txt = f"{d['theta']:+.1f}°" if ok else "--"
    txt(f"角度: {theta_txt}", (tx, y1 + 78), F_S, TEXT)

    score_txt = f"{d['score']:.2f}" if ok else "--"
    status = "已识别" if ok else "未识别"
    txt(f"置信度: {score_txt}", (x1 + 16, y1 + 124), F_S, DIM)
    txt(f"状态: {status}", (x1 + 130, y1 + 124), F_S, GREEN if ok else RED)

# ================= 画中画(相机) =================
def draw_pip(canvas, frame, t):
    s = STATE
    x1, y1, x2, y2 = PIP
    ok = s["det"]["is_detected"]
    bc = GREEN if ok else (RED if s["alarm"] > 0 else LINE)
    if frame is not None:
        canvas[y1 + 8:y2 - 34, x1 + 8:x2 - 8] = cv2.resize(frame, (x2 - x1 - 16, y2 - y1 - 42))
    else:
        cv2.rectangle(canvas, (x1 + 8, y1 + 8), (x2 - 8, y2 - 34), (10, 14, 24), -1)
        txt("NO SIGNAL", (x1 + 90, y1 + 110), F_M, DIM)
    wire(canvas, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], bc, 2, True)
    L = 18
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(canvas, (cx, cy), (cx + dx * L, cy), CYAN, 2)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * L), CYAN, 2)

    d = s["det"]
    if ok:
        fx, fy = (x2 - x1 - 16) / config.CANVAS_W, (y2 - y1 - 42) / config.CANVAS_H
        px, py = x1 + 8 + int(d["cx"] * fx), y1 + 8 + int(d["cy"] * fy)
        cv2.drawMarker(canvas, (px, py), RED, cv2.MARKER_CROSS, 16, 2)
        txt(f"旋转角度 θ: {d['theta']:+.1f}°", (x1 + 12, y2 - 30), F_S, GREEN)
        txt(f"置信度 {d['score']:.2f}", (x2 - 120, y2 - 30), F_S, GREEN)
    else:
        txt("旋转角度 θ: --", (x1 + 12, y2 - 30), F_S, DIM)
        txt("单击=调参", (x2 - 90, y2 - 30), F_S, DIM)
    txt("AI CAMERA", (x2 - 120, y1 + 14), F_S, CYAN)

def draw_bar(canvas):
    s = STATE
    bw, bh = 560, 72
    bx, by = (W - bw) // 2, H - 96
    alpha_rect(canvas, (bx, by, bx + bw, by + bh), (14, 20, 34), 0.9)
    wire(canvas, [(bx, by), (bx + bw, by), (bx + bw, by + bh), (bx, by + bh)], LINE, 1, True)
    items = [("btn_auto", "▶" if not s["running"] else "■", GREEN if not s["running"] else AMBER),
             ("btn_pause", "⏸", AMBER), ("btn_reset", "↺", DIM),
             ("estop", "急停", RED), ("ser_open", "⌁", GREEN if s["serial_connected"] else DIM),
             ("drawer", "⚙", CYAN if s["drawer"] else DIM),
             ("console", "≣", CYAN if s["console"] else DIM)]
    for i, (bid, glyph, col) in enumerate(items):
        cx = bx + 46 + i * 78
        cy = by + bh // 2
        if bid == "estop":
            cv2.circle(canvas, (cx, cy), 24, RED, -1)
            cv2.circle(canvas, (cx, cy), 24, (20, 20, 30), 2)
            txt("急停", (cx - 17, cy - 11), F_S, TEXT)
        else:
            circle(canvas, (cx, cy), 24, col, 2)
            if bid == "btn_auto":
                tri = np.array([(cx - 8, cy - 12), (cx - 8, cy + 12), (cx + 14, cy)], np.int32)
                cv2.fillPoly(canvas, [tri], col) if glyph == "▶" else cv2.rectangle(canvas, (cx - 11, cy - 11), (cx + 11, cy + 11), col, -1)
            elif bid == "btn_pause":
                cv2.rectangle(canvas, (cx - 12, cy - 12), (cx - 4, cy + 12), col, -1)
                cv2.rectangle(canvas, (cx + 4, cy - 12), (cx + 12, cy + 12), col, -1)
            elif bid == "btn_reset":
                cv2.ellipse(canvas, (cx, cy), (15, 15), 0, 40, 340, col, 3)
                cv2.fillPoly(canvas, [np.array([(cx + 13, cy - 16), (cx + 22, cy - 6), (cx + 8, cy - 4)], np.int32)], col)
            elif bid == "ser_open":
                cv2.fillPoly(canvas, [np.array([(cx + 3, cy - 16), (cx - 8, cy + 2), (cx - 1, cy + 2), (cx - 4, cy + 16), (cx + 9, cy - 3), (cx + 1, cy - 3)], np.int32)], col)
            elif bid == "drawer":
                cv2.circle(canvas, (cx, cy), 7, col, 2)
                for k in range(6):
                    a2 = k * np.pi / 3
                    cv2.line(canvas, (int(cx + 11 * np.cos(a2)), int(cy + 11 * np.sin(a2))),
                             (int(cx + 16 * np.cos(a2)), int(cy + 16 * np.sin(a2))), col, 2)
            elif bid == "console":
                for k in range(3):
                    cv2.line(canvas, (cx - 13, cy - 9 + k * 9), (cx + 13, cy - 9 + k * 9), col, 3)
        BUTTONS.append({"id": bid, "rect": (cx - 26, cy - 26, cx + 26, cy + 26)})
        if bid in ("btn_auto", "btn_pause", "ser_open", "drawer", "console"):
            txt({"btn_auto": "启动", "btn_pause": "暂停", "ser_open": "串口",
                 "drawer": "手动", "console": "日志"}[bid],
                (cx - 15, cy + 28), F_S - 2, DIM)

def draw_drawer(canvas):
    s = STATE
    if not s["drawer"]:
        return
    x1, x2, y1, y2 = 1170, W - 20, 330, H - 120
    alpha_rect(canvas, (x1, y1, x2, y2), (14, 20, 34), 0.93)
    wire(canvas, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], LINE, 1, True)
    txt("手动调试 MANUAL", (x1 + 18, y1 + 12), F_M, CYAN)
    acts = [("m_fwd", "滑台正向", CYAN), ("m_rev", "滑台反向", AMBER),
            ("m_stop", "滑台停止", RED), ("act_flip", "翻转 0°⇄180°", AMBER),
            ("act_press", "冲压一次", AMBER), ("act_rot", "转盘 180°", CYAN),
            ("m_home", "整机回零", GREEN), ("drawer", "收起抽屉", DIM)]
    for i, (bid, label, col) in enumerate(acts):
        ry = y1 + 52 + i * 58
        cv2.rectangle(canvas, (x1 + 16, ry), (x2 - 16, ry + 46), (26, 36, 54), -1)
        wire(canvas, [(x1 + 16, ry), (x2 - 16, ry), (x2 - 16, ry + 46), (x1 + 16, ry + 46)], col, 1, True)
        cv2.rectangle(canvas, (x1 + 16, ry), (x1 + 22, ry + 46), col, -1)
        txt(label, (x1 + 40, ry + 11), F_S, TEXT)
        BUTTONS.append({"id": bid, "rect": (x1 + 16, ry, x2 - 16, ry + 46)})

def draw_console(canvas):
    s = STATE
    if not s["console"]:
        return
    x1, y1, x2, y2 = 340, 60, 1080, 236
    alpha_rect(canvas, (x1, y1, x2, y2), (10, 15, 26), 0.92)
    wire(canvas, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], LINE, 1, True)
    txt("运行日志 LOG", (x1 + 16, y1 + 10), F_S, CYAN)
    for i, (lv, ln) in enumerate(s["log"][-5:]):
        col = {"INFO": DIM, "OK": GREEN, "WARN": AMBER, "ERR": RED}[lv]
        txt(ln, (x1 + 16, y1 + 42 + i * 27), F_S, col)

def draw_topline(canvas):
    s = STATE
    cv2.line(canvas, (0, 46), (W, 46), (40, 56, 80), 1)
    txt("◈ 全自动智能装配平台 · DIGITAL TWIN", (20, 12), F_M, TEXT)
    st = f"串口 {s['serial_port']}@{s['baud']} " + ("●已连接" if s["serial_connected"] else "○未连接")
    txt(st, (560, 16), F_S, GREEN if s["serial_connected"] else DIM)
    takt = f"平均节拍 {np.mean(s['takt_list']):.1f}s" if s["takt_list"] else "平均节拍 --"
    txt(f"循环 #{s['cycles']}   {takt}   FSM:{s['confirm_cnt']}/{config.FSM_CONFIRM_FRAMES}",
        (860, 16), F_S, CYAN)
    txt(datetime.datetime.now().strftime("%H:%M:%S"), (W - 100, 16), F_S, DIM)

# ================= 事件 =================
MANUAL_BIDS = {"m_fwd", "m_rev", "m_stop", "act_flip", "act_press", "act_rot", "m_home"}

def on_button(b):
    s, sm = STATE, STATE["sim"]
    bid = b["id"]
    if bid in MANUAL_BIDS and s["running"]:
        log("自动运行中,禁止手动操作!", "WARN")
        return

    if bid == "btn_auto":
        if s["running"]:
            s["running"] = False; log("流程停止")
        else:
            s.update({"running": True, "paused": False, "flow_done": False,
                      "flow_step": -1, "step_timer": 0.0})
            log("自动流程启动")
    elif bid == "btn_pause":
        s["paused"] = not s["paused"]; log("暂停" if s["paused"] else "继续")
    elif bid == "btn_reset":
        FLOW.reset(); log("流程复位")
    elif bid == "estop":
        estop_cmd = getattr(messages, "CMD_ESTOP", None)
        if estop_cmd is not None:
            try:
                FLOW._send(estop_cmd, "急停(下发下位机)")
            except Exception as e:
                log(f"急停指令下发失败: {e}", "ERR")
        FLOW.reset(hard=True)
    elif bid == "ser_open":
        if LINK is None:
            log("串口链路未初始化", "ERR")
        elif s["serial_connected"]:
            try:
                LINK.disconnect()
            except Exception as e:
                log(f"串口关闭异常: {e}", "ERR")
            s["serial_connected"] = False; log("串口关闭")
        else:
            LINK.port, LINK.baud = s["serial_port"], s["baud"]
            try:
                s["serial_connected"] = LINK.connect()
                tag = "(模拟)" if getattr(LINK, "simulated", False) else ""
                log(f"串口 {s['serial_port']}@{s['baud']} 已连接{tag}", "OK")
            except Exception as e:
                s["serial_connected"] = False
                log(f"串口连接失败: {e}", "ERR")
    elif bid in ("drawer", "console"):
        s[bid] = not s[bid]
    elif bid == "m_fwd":
        sm["vel"] = 240; s["motor"] = "正向"
    elif bid == "m_rev":
        sm["vel"] = -240; s["motor"] = "反向"
    elif bid == "m_stop":
        sm["vel"] = 0; sm["x_t"] = sm["x"]; s["motor"] = "停止"
        FLOW._send(messages.CMD_MOTOR_STOP, "滑台停止")
    elif bid == "act_flip":
        sm["flip_t"] = 0.0 if sm["flip_t"] == 1.0 else 1.0
        FLOW._send(messages.CMD_FLIP, "翻转机构(手动)")
    elif bid == "act_press":
        sm["press_t"] = 1.0
        FLOW._send(messages.CMD_PRESS, "冲压机构(手动)")
    elif bid == "act_rot":
        sm["table_t"] += 180
        FLOW._send(messages.CMD_ROTATE, "旋转气缸(手动)")
    elif bid == "m_home":
        sm.update({"x_t": POS[0], "vel": 0, "flip_t": 0, "press_t": 0, "part": "slider"})
        log("整机回零")
    elif bid.startswith("ord_icon"):
        v = int(bid[-1])
        if 0 <= v < 3: s["order_icon"] = v
    elif bid.startswith("ord_color"):
        v = int(bid[-1])
        if 0 <= v < len(config.COLOR_CHOICES): s["order_color"] = v

def make_mouse_callback(processor):
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDBLCLK:
            FLOW.reset(hard=True)
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        px1, py1, px2, py2 = PIP
        if px1 <= x <= px2 and py1 <= y <= py2:
            toggle_tuner(processor)
            return
        for b in reversed(BUTTONS):
            x1, y1, x2, y2 = b["rect"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                on_button(b)
                return
    return on_mouse

TUNER_WIN = "HSV_TUNER"
def toggle_tuner(processor):
    s = STATE
    if s["tuner_on"]:
        cv2.destroyWindow(TUNER_WIN); s["tuner_on"] = False
        processor.lower_red, processor.upper_red = tuple(config.LOWER_RED), tuple(config.UPPER_RED)
        log("调参关闭,参数自愈复位")
    else:
        cv2.namedWindow(TUNER_WIN); cv2.resizeWindow(TUNER_WIN, 420, 140)
        cv2.createTrackbar("H low", TUNER_WIN, config.LOWER_RED[0], 179,
                           lambda v: setattr(processor, "lower_red", (v,) + processor.lower_red[1:]))
        cv2.createTrackbar("H high", TUNER_WIN, config.UPPER_RED[0], 179,
                           lambda v: setattr(processor, "upper_red", (v,) + processor.upper_red[1:]))
        s["tuner_on"] = True
        log("HSV 调参面板已打开")

# ================= 主循环 =================
BUTTONS = []
PACKER = messages.SerialMessagePacker()
LINK = messages.SerialLink(config.SERIAL_PORT, config.BAUD_RATE)
FLOW = FlowController(PACKER, LINK)

def build_ui(frame=None, t=0.0):
    global BUTTONS
    BUTTONS = []
    s = STATE
    canvas = np.full((H, W, 3), BG, np.uint8)
    draw_twin(canvas, t)
    draw_order_ticket(canvas)
    draw_recognition_panel(canvas)
    draw_pip(canvas, frame, t)
    draw_bar(canvas)
    draw_drawer(canvas)
    draw_console(canvas)
    draw_topline(canvas)

    d = s["det"]
    if d["is_detected"] and abs(d["theta"]) <= config.ANGLE_ERROR_LIMIT:
        msg, col = "✓ 合格 · 允许装配", GREEN
        s["alarm"] = 0.0
    elif d["is_detected"]:
        msg, col = "✗ 角度超差", RED
        s["alarm"] = 0.5
    else:
        msg, col = "… 等待目标", DIM
    cv2.line(canvas, (0, H - 14), (W, H - 14), col if d["is_detected"] else (40, 50, 70), 3)
    txt(msg, (20, H - 44), F_S, col)
    for i in range(5):
        seg = s["progress"] * 5
        col2 = GREEN if i < int(seg) else (CYAN if i < seg else (35, 45, 62))
        cv2.rectangle(canvas, (W - 260 + i * 46, H - 42), (W - 222 + i * 46, H - 30), col2, -1)
    if s["alarm"] > 0:
        s["alarm"] -= 1 / 60
        cv2.rectangle(canvas, (0, 0), (W - 1, H - 1), RED, 4)
    return flush(canvas)

def _read_camera(cam):
    try:
        ret = cam.read()
        if isinstance(ret, tuple):
            ok, frame = ret[0], ret[1]
        else:
            frame, ok = ret, ret is not None
        if not ok or frame is None:
            return False, None
        return True, frame
    except Exception as e:
        print(f"[WARN] 相机读取异常: {e}")
        return False, None

def main():
    STATE.update(default_state())
    cam = ThreadedCamera(config.CAMERA_SOURCE)
    processor = VisionProcessor()
    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(config.WINDOW_NAME, W, H)
    cv2.setMouseCallback(config.WINDOW_NAME, make_mouse_callback(processor))
    log("就绪:底部栏操作,⚙=手动抽屉,≣=日志台,双击急停")
    last = time.time()
    try:
        while True:
            now = time.time()
            dt, last = now - last, now
            ok, frame = _read_camera(cam)
            if ok:
                try:
                    STATE["det"] = processor.process_frame(frame)
                except Exception as e:
                    print(f"[WARN] 视觉处理异常: {e}")
            sim_update(dt)
            FLOW.update(dt, STATE["det"])
            if STATE["serial_connected"] and LINK is not None and hasattr(LINK, "heartbeat_tick"):
                try:
                    LINK.heartbeat_tick(PACKER)
                except Exception as e:
                    print(f"[WARN] 心跳发送异常: {e}")
            cv2.imshow(config.WINDOW_NAME, build_ui(frame if ok else None, now))
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break
    except Exception:
        traceback.print_exc()
    finally:
        try:
            cam.release()
        except Exception:
            pass
        cv2.destroyAllWindows()
        log("退出,资源已释放")

def render_preview(path="preview_twin.png"):
    STATE.update(default_state())
    STATE.update({"running": True, "flow_step": 2, "serial_connected": True,
                  "order_icon": 1, "cycles": 12, "takt_list": [19.2, 18.4, 20.1],
                  "progress": 0.52, "console": True})
    STATE["sim"].update({"x": 740.0, "x_t": 760.0, "flip": 0.55, "flip_t": 1.0,
                         "press": 0.0, "table": 0.0, "table_t": 0.0, "part": "slider",
                         "belt": 18.0})
    STATE["det"] = {"is_detected": True, "color": "红色", "icon_id": 1,
                    "theta": -8.5, "cx": 322, "cy": 214, "score": 0.87}
    for lv, m in [("OK", "识别确认:图标2/红色 θ=-8.5° -> 滑台前往位置3"),
                  ("OK", "下发 翻转机构: AA 10 00 00 00 BA"),
                  ("INFO", "------ 装配任务 ------"),
                  ("WARN", "光照波动,确认计数回退(FSM 容错)"),
                  ("INFO", "零件就位,等待翻转放料")]:
        STATE["log"].append((lv, f"[14:0{len(STATE['log'])}:00] {m}"))
    from drivers import MockCamera
    cam = MockCamera(config.CAMERA_SOURCE)
    _, frame = cam.read()
    cv2.imwrite(path, build_ui(frame, t=3.2))
    cam.release()
    return path

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--preview":
        print(render_preview())
    else:
        main()
